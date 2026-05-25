import numpy as np
import torch
from torch import nn
from tqdm import tqdm
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader, Subset, ConcatDataset
from utils.inc_net import IncrementalNet
from methods.base import BaseLearner
from utils.data_manager import partition_data, DatasetSplit, average_weights, setup_seed, pil_loader
from attacks import PatternSynthesizer, BackdoorDataset, get_malicious_clients
import copy
import os
from PIL import Image
from torchvision import transforms
import logging
import datetime


# ─────────────────────────────────────────────────────────────
# IndexedDataset  — BUG FIX: __len__ was len(self.indices)
# ─────────────────────────────────────────────────────────────
class IndexedDataset(Dataset):
    def __init__(self, dataset, indices, transform):
        self.images    = dataset.images[indices]
        self.labels    = dataset.labels[indices]
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = self.transform(Image.fromarray(self.images[idx]))
        label = self.labels[idx]
        return idx, image, label


def normalize(tensor, mean, std, reverse=False):
    if reverse:
        _mean = [-m / s for m, s in zip(mean, std)]
        _std  = [1 / s for s in std]
    else:
        _mean = mean
        _std  = std
    _mean  = torch.as_tensor(_mean, dtype=tensor.dtype, device=tensor.device)
    _std   = torch.as_tensor(_std,  dtype=tensor.dtype, device=tensor.device)
    return (tensor - _mean[None, :, None, None]) / (_std[None, :, None, None])


class Normalizer:
    def __init__(self, mean, std):
        self.mean = mean
        self.std  = std
    def __call__(self, x, reverse=False):
        return normalize(x, self.mean, self.std, reverse=reverse)


def label_distribution(labels: np.ndarray) -> dict:
    unique, counts = np.unique(labels, return_counts=True)
    return dict(zip(unique, counts))


class CustomConcatDataset(ConcatDataset):
    def __init__(self, datasets, transform, args, logger):
        self.use_path  = args['dataset'] == 'tiny_imagenet'
        datasets       = [*datasets[0], *datasets[1]]
        self.labels    = np.concatenate([ds.labels  for ds in datasets])
        self.images    = np.concatenate([ds.images  for ds in datasets])
        self.transform = transform
        LD = label_distribution(self.labels)
        logger.info("Label Distribution: %s" % str(LD))
        print(LD)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        if self.use_path:
            image = self.transform(pil_loader(self.images[idx]))
        else:
            image = self.transform(Image.fromarray(self.images[idx]))
        return idx, image, self.labels[idx]


class FLDataSelector:
    def __init__(self, num_clients, local_features, query_budget):
        self.num_clients    = num_clients
        self.local_features = local_features
        self.query_budget   = query_budget
        self.P = [self._ortho(f.shape[0]) for f in local_features]
        self.Q = self._ortho(local_features[0].shape[1])

    def _ortho(self, size):
        Q, _ = torch.linalg.qr(torch.randn(size, size))
        return Q

    def mask_local_data(self):
        return [self.P[i] @ f @ self.Q for i, f in enumerate(self.local_features)]

    def compute_local_leverage_scores(self, masked):
        scores = []
        for f in masked:
            U, _, _ = torch.svd(f)
            tau = torch.norm(U, dim=1) ** 2
            tau /= tau.sum()
            scores.append(tau)
        return scores

    def aggregate_leverage_scores(self, scores):
        w     = torch.tensor([1.0 / self.num_clients] * self.num_clients)
        all_s = torch.cat([tau * w[i] for i, tau in enumerate(scores)])
        return all_s / all_s.sum()

    def sample_data(self, p):
        per_client = self.query_budget // self.num_clients
        selected   = {i: [] for i in range(self.num_clients)}
        start = 0
        for i, f in enumerate(self.local_features):
            end      = start + len(f)
            client_p = p[start:end]
            sampled  = torch.multinomial(client_p, per_client, replacement=True)
            selected[i] = sampled.cpu().numpy()
            start = end
        remaining = self.query_budget - sum(len(v) for v in selected.values())
        if remaining > 0:
            extra = torch.multinomial(p, remaining, replacement=True).tolist()
            start = 0
            for idx in extra:
                for i, f in enumerate(self.local_features):
                    end = start + len(f)
                    if start <= idx < end:
                        selected[i].append(idx)
                        break
                    start = end
        return selected


class TaskAwareTemperatureLoss(nn.Module):
    def __init__(self, num_old_classes, T_old=0.5, T_new=1.5, w_old=10, w_new=1.0):
        super().__init__()
        self.num_old_classes = num_old_classes
        self.T_old = T_old
        self.T_new = T_new
        self.w_old = w_old
        self.w_new = w_new

    def forward(self, logits, labels):
        device        = logits.device
        old_logits    = logits[:, :self.num_old_classes] / self.T_old
        new_logits    = logits[:, self.num_old_classes:] / self.T_new
        scaled        = torch.cat([old_logits, new_logits], dim=1)
        is_old        = labels < self.num_old_classes
        sample_temp   = torch.where(
            is_old,
            torch.tensor(self.T_old, device=device),
            torch.tensor(self.T_new, device=device)
        ).view(-1, 1)
        scaled        = scaled / sample_temp
        weights       = torch.where(
            is_old,
            torch.tensor(self.w_old, device=device),
            torch.tensor(self.w_new, device=device)
        )
        losses = F.cross_entropy(scaled, labels, reduction='none')
        return (losses * weights).mean()


# ─────────────────────────────────────────────────────────────
# BBBB = FedCBDR
# ─────────────────────────────────────────────────────────────
class BBBB(BaseLearner):
    def __init__(self, args):
        super().__init__(args)
        self._network  = IncrementalNet(args, False)
        self.class_order = torch.tensor(args["class_order"], device=args["gpu"])
        self.args      = args
        self.mem_size  = args['mem_size']
        self.r         = args['r']
        self.ltc       = args['ltc']
        self.transform, self.normalizer = self._get_norm_and_transform(args["dataset"])
        self.selected_data_indices = []
        self.retained_ds_all       = [[] for _ in range(args['num_users'])]

        # ── attack setup ──────────────────────────────────────────────
        self.attack_type       = args.get("attack_type", "none")
        self.malicious_clients = get_malicious_clients(
            args["num_users"],
            args.get("malicious_frac", 0.2),
            args["seed"]
        )
        self.synthesizer = PatternSynthesizer(trigger_size=3, target_label=0)

        # ── adversarial training flag ─────────────────────────────────
        # when True: mix FGSM examples into local training (defense)
        self.adv_train = args.get("adv_train", False)
        self.fgsm_eps  = args.get("fgsm_eps", 0.03)

        print(f"[ATTACK] type={self.attack_type} | malicious={self.malicious_clients}")
        print(f"[DEFENSE] adv_train={self.adv_train} | epsilon={self.fgsm_eps}")

    # ─────────────────────────────────────────
    def _get_norm_and_transform(self, dataset):
        if dataset in ("cifar10", "cifar100"):
            dn = dict(mean=(0.5071, 0.4867, 0.4408), std=(0.2675, 0.2565, 0.2761))
        elif dataset == "tiny_imagenet":
            dn   = dict(mean=[0.4802, 0.4481, 0.3975], std=[0.2302, 0.2265, 0.2262])
            trsf = transforms.Compose([
                transforms.RandomCrop(64, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(**dn),
            ])
            return trsf, Normalizer(**dn)
        trsf = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=63/255),
            transforms.ToTensor(),
            transforms.Normalize(**dn),
        ])
        return trsf, Normalizer(**dn)

    # ─────────────────────────────────────────
    def _get_client_dataset(self, client_idx):
        self.train_dataset = self.data_manager.get_dataset(
            np.arange(self._known_classes, self._total_classes),
            source="train", mode="train",
        )
        return DatasetSplit(self.train_dataset, self.user_groups[client_idx])

    # ─────────────────────────────────────────
    # after_task: clean acc + FGSM acc + ASR
    # ─────────────────────────────────────────
    def after_task(self):
        self._known_classes = self._total_classes
        self._old_network   = self._network.copy().freeze()

        # 1. clean accuracy
        test_acc = self._compute_accuracy(self._old_network, self.test_loader)
        self.logger.info("After Task %d | Clean Acc: %.2f" % (self._cur_task, test_acc))
        print(f"After Task {self._cur_task} | Clean Acc  : {test_acc:.2f}%")

        # 2. FGSM robust accuracy (inference-phase white-box attack, always measured)
        fgsm_acc = self._compute_fgsm_accuracy(epsilon=self.fgsm_eps)
        self.logger.info("After Task %d | FGSM Acc: %.2f" % (self._cur_task, fgsm_acc))
        print(f"After Task {self._cur_task} | FGSM Acc   : {fgsm_acc:.2f}%")
        print(f"After Task {self._cur_task} | FGSM Drop  : {test_acc - fgsm_acc:.2f}%")

        # 3. ASR — only for poisoning attacks
        if self.attack_type != "none":
            asr = self._compute_asr()
            self.logger.info("After Task %d | ASR: %.2f" % (self._cur_task, asr))
            print(f"After Task {self._cur_task} | ASR        : {asr:.2f}%")

    # ─────────────────────────────────────────
    # FGSM inference attack
    # From lecture: Fast Gradient Sign Method (Goodfellow et al. 2014)
    # x_adv = x + epsilon * sign( grad_x( Loss(f(x), y) ) )
    # WHITE-BOX: uses model gradients directly
    # ─────────────────────────────────────────
    def _compute_fgsm_accuracy(self, epsilon=0.03):
        model = self._old_network
        model.eval()
        correct, total = 0, 0

        for batch in self.test_loader:
            _, images, labels = batch if len(batch) == 3 else (None, *batch)
            images = images.cuda()
            labels = labels.cuda().long().clamp(0, self._known_classes - 1)

            # compute gradient w.r.t. input
            images.requires_grad_(True)
            out  = model(images)["logits"][:, :self._known_classes]
            loss = F.cross_entropy(out, labels)
            model.zero_grad()
            loss.backward()

            # FGSM perturbation
            adv_images = (images.detach()
                          + epsilon * images.grad.data.sign()).detach()

            # evaluate on adversarial images
            with torch.no_grad():
                adv_out = model(adv_images)["logits"][:, :self._known_classes]
                preds   = adv_out.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total   += len(labels)

        return 100.0 * correct / total if total > 0 else 0.0

    # ─────────────────────────────────────────
    # ASR measurement
    # ─────────────────────────────────────────
    def _compute_asr(self):
        triggered_ds     = BackdoorDataset(self.test_loader.dataset, self.synthesizer)
        triggered_loader = DataLoader(triggered_ds, batch_size=256,
                                      shuffle=False, num_workers=0)
        self._old_network.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for _, images, labels in triggered_loader:
                images = images.cuda()
                labels = labels.cuda()
                preds  = self._old_network(images)["logits"].argmax(dim=1)
                correct += (preds == labels).sum().item()
                total   += len(labels)
        return 100.0 * correct / total if total > 0 else 0.0

    # ─────────────────────────────────────────
    def _select_data_for_retention(self):
        all_features, all_indices = [], []
        for cid in range(self.args["num_users"]):
            try:
                feats, idxs = self._extract_client_features(cid)
                if len(feats) > 0:
                    all_features.append(feats)
                    all_indices.append(idxs)
            except ValueError as e:
                print(f"Client {cid} error: {e}")
        if not all_features:
            print("No features extracted, skipping.")
            return
        budget   = int((self._total_classes - self._known_classes) * self.mem_size)
        selector = FLDataSelector(self.args["num_users"], all_features, budget)
        masked   = selector.mask_local_data()
        scores   = selector.compute_local_leverage_scores(masked)
        p        = selector.aggregate_leverage_scores(scores)
        self.selected_data_indices = selector.sample_data(p)

    def _extract_client_features(self, client_idx):
        if not hasattr(self, "_known_classes") or not hasattr(self, "_total_classes"):
            raise ValueError("Class counters not set.")
        client_ds = self._get_client_dataset(client_idx)
        loader    = DataLoader(
            client_ds, batch_size=self.args["local_bs"], shuffle=False,
            num_workers=self.args["num_worker"], pin_memory=True,
            multiprocessing_context=self.args["mulc"],
            persistent_workers=True, drop_last=False
        )
        features, indices = [], []
        self._network.eval()
        with torch.no_grad():
            for batch_idx, (_, images, _) in enumerate(loader):
                images = images.cuda()
                feat   = self._network(images)["att"]
                features.append(feat.cpu())
                start = batch_idx * self.args["local_bs"]
                indices.extend(range(start, start + images.size(0)))
        return torch.cat(features, dim=0), indices

    def _get_retained_dataset(self, client_idx):
        client_ds = self._get_client_dataset(client_idx)
        return IndexedDataset(
            client_ds,
            self.selected_data_indices[client_idx],
            self.transform
        )

    def _poison_retained_dataset(self, dataset):
        """
        Poison replay buffer: white patch trigger + all labels → 0
        Operates on raw uint8 numpy images before normalization.
        """
        poisoned = dataset.images.copy()
        t = self.synthesizer.trigger_size
        poisoned[:, -t:, -t:, :] = 255
        dataset.images = poisoned
        dataset.labels = np.zeros(len(dataset.labels), dtype=dataset.labels.dtype)
        print(f"[ATTACK] Poisoned {len(poisoned)} replay samples")
        return dataset

    # ─────────────────────────────────────────
    # FGSM adversarial training helper
    # Used inside local training when --adv_train is set
    # Generates adversarial examples on the fly during training
    # ─────────────────────────────────────────
    def _fgsm_examples(self, model, images, labels):
        """
        Generate FGSM adversarial examples during training.
        From lecture: adversarial training = train on clean + adversarial data.
        """
        images = images.clone().detach().requires_grad_(True)
        out    = model(images)["logits"]
        out    = out[:, :self._total_classes]
        labels_c = labels.clamp(0, self._total_classes - 1)
        loss   = F.cross_entropy(out, labels_c)
        model.zero_grad()
        loss.backward()
        adv    = (images.detach() + self.fgsm_eps * images.grad.data.sign()).detach()
        return adv

    # ─────────────────────────────────────────
    def incremental_train(self, data_manager, logger):
        self.logger       = logger
        self.data_manager = data_manager
        self._cur_task   += 1
        self._total_classes = self._known_classes + data_manager.get_task_size(self._cur_task)
        self._network.update_fc(self._total_classes)
        self._network.cuda()
        print("Learning on {}-{}".format(self._known_classes, self._total_classes))

        train_dataset = data_manager.get_dataset(
            np.arange(self._known_classes, self._total_classes),
            source="train", mode="train",
        )
        test_dataset = data_manager.get_dataset(
            np.arange(0, self._total_classes), source="test", mode="test"
        )
        self.test_loader = DataLoader(
            test_dataset, batch_size=256, shuffle=False,
            num_workers=self.args["num_worker"],
            multiprocessing_context=self.args["mulc"],
            persistent_workers=True
        )
        if self._cur_task > 0:
            self.old_loader = DataLoader(
                data_manager.get_dataset(
                    np.arange(0, self._known_classes), source="test", mode="test"),
                batch_size=256, shuffle=False,
                num_workers=self.args["num_worker"],
                multiprocessing_context=self.args["mulc"],
                persistent_workers=True
            )
            self.new_loader = DataLoader(
                data_manager.get_dataset(
                    np.arange(self._known_classes, self._total_classes),
                    source="test", mode="test"),
                batch_size=256, shuffle=False,
                num_workers=self.args["num_worker"],
                multiprocessing_context=self.args["mulc"],
                persistent_workers=True
            )
        self._fl_train(train_dataset, self.test_loader)

    # ─────────────────────────────────────────
    def _fl_train(self, train_dataset, test_loader):
        self._network.cuda()
        self.best_model  = None
        self.lowest_loss = np.inf

        prog_bar  = tqdm(range(self.args["com_round"]))
        optimizer = torch.optim.SGD(
            self._network.parameters(), lr=self.args['local_lr'],
            momentum=0.9, weight_decay=self.args['weight_decay']
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, self.args["com_round"], eta_min=1e-3
        )
        user_groups, _ = partition_data(
            train_dataset.labels, beta=self.args["beta"],
            n_parties=self.args["num_users"]
        )
        self.user_groups = user_groups

        for _, com in enumerate(prog_bar):
            local_weights = []
            idxs_users    = range(self.args["num_users"])
            loss_weight   = []

            for idx in idxs_users:
                local_ds = DatasetSplit(train_dataset, self.user_groups[idx])
                if self._cur_task > 0:
                    print('xxx', local_ds.labels.shape)
                    local_ds = CustomConcatDataset(
                        [[local_ds], self.retained_ds_all[idx]],
                        self.transform, self.args, self.logger
                    )
                    print('####', local_ds.labels.shape)
                local_loader = DataLoader(
                    local_ds, batch_size=self.args["local_bs"],
                    shuffle=True, drop_last=False,
                    num_workers=self.args["num_worker"], pin_memory=True,
                    multiprocessing_context=self.args["mulc"],
                    persistent_workers=True
                )
                if self._cur_task == 0:
                    w, loss = self._local_update(
                        copy.deepcopy(self._network), local_loader,
                        scheduler.get_last_lr()[0], idx
                    )
                else:
                    w, loss = self._local_finetune(
                        self._old_network, copy.deepcopy(self._network),
                        local_loader, self._cur_task, idx,
                        scheduler.get_last_lr()[0]
                    )
                local_weights.append(copy.deepcopy(w))
                loss_weight.append(loss)
                del local_loader, w
                torch.cuda.empty_cache()

            scheduler.step()
            if sum(loss_weight) < self.lowest_loss:
                self.lowest_loss = sum(loss_weight)
                self.best_model  = copy.deepcopy(self._network.state_dict())

            global_weights = average_weights(local_weights)
            self._network.load_state_dict(global_weights)

            if com % 1 == 0:
                scale    = self.args['scale'] if self._cur_task > 0 else False
                test_acc = self._compute_accuracy(
                    self._network, test_loader,
                    scale=scale, old_classes=self._known_classes
                )
                if self._cur_task > 0:
                    old_acc = self._compute_accuracy(
                        copy.deepcopy(self._network), self.old_loader)
                    new_acc = self._compute_accuracy(
                        copy.deepcopy(self._network), self.new_loader)
                    print(f"Task {self._cur_task} | Round {com+1} | "
                          f"Test {test_acc:.2f} Old {old_acc:.2f} New {new_acc:.2f}")
                info = (f"Task {self._cur_task}, Epoch {com+1}/"
                        f"{self.args['com_round']} =>  Test_accy {test_acc:.2f}")
                self.logger.info(info)
                prog_bar.set_description(info)

        # end of rounds: build replay buffer
        self._select_data_for_retention()
        for idx in idxs_users:
            retained = self._get_retained_dataset(idx)
            if (self.attack_type == "backdoor"
                    and idx in self.malicious_clients):
                retained = self._poison_retained_dataset(retained)
            self.retained_ds_all[idx].append(retained)

        del self.best_model
        torch.cuda.empty_cache()

    # ─────────────────────────────────────────
    # _local_update: Task 0 — CE loss
    # + label flip attack
    # + adversarial training defense (if --adv_train)
    # ─────────────────────────────────────────
    def _local_update(self, model, train_data_loader, lr, client_id):
        model.train()
        total_loss = 0
        optimizer  = torch.optim.SGD(
            model.parameters(), lr=lr, momentum=0.9,
            weight_decay=self.args['weight_decay']
        )
        for it in range(self.args["local_ep"]):
            epoch_losses = []
            for _, images, labels in train_data_loader:
                images, labels = images.cuda(), labels.cuda()

                # ── label flip attack ────────────────────────────────
                if (self.attack_type == "label_flip"
                        and client_id in self.malicious_clients):
                    labels = (labels + 1) % self._total_classes

                # ── adversarial training defense ─────────────────────
                # Generate FGSM examples and mix with clean batch
                if self.adv_train:
                    adv_images = self._fgsm_examples(model, images, labels)
                    images  = torch.cat([images, adv_images], dim=0)
                    labels  = torch.cat([labels, labels],     dim=0)

                out  = model(images)["logits"]
                loss = F.cross_entropy(out, labels)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                epoch_losses.append(loss.item())
                if it == 0:
                    total_loss += loss.detach()
            self.logger.info('Epoch %d Loss %.4f' % (it, np.mean(epoch_losses)))
        return model.state_dict(), total_loss

    # ─────────────────────────────────────────
    # _local_finetune: Tasks > 0 — TTS loss
    # + label flip attack
    # + adversarial training defense (if --adv_train)
    # ─────────────────────────────────────────
    def _local_finetune(self, teacher, model, train_data_loader,
                        task_id, client_id, lr):
        model.train()
        teacher.eval()
        total_loss = 0
        optimizer  = torch.optim.SGD(
            model.parameters(), lr=lr, momentum=0.9,
            weight_decay=self.args['weight_decay']
        )
        loss_fn = TaskAwareTemperatureLoss(
            self._known_classes,
            self.args['tau_old'], self.args['tau_new'],
            self.args['w_old'],   self.args['w_new']
        )
        for it in range(self.args["local_ep"]):
            epoch_losses = []
            for _, images, labels in train_data_loader:
                images, labels = images.cuda(), labels.cuda()

                # ── label flip attack ────────────────────────────────
                if (self.attack_type == "label_flip"
                        and client_id in self.malicious_clients):
                    labels = (labels + 1) % self._total_classes

                # ── adversarial training defense ─────────────────────
                if self.adv_train:
                    adv_images = self._fgsm_examples(model, images, labels)
                    images  = torch.cat([images, adv_images], dim=0)
                    labels  = torch.cat([labels, labels],     dim=0)

                out  = model(images)["logits"]
                loss = loss_fn(out, labels)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                epoch_losses.append(loss.item())
                if it == 0:
                    total_loss += loss.detach()
            self.logger.info('Epoch %d Loss CE %.4f' % (it, np.mean(epoch_losses)))
        return model.state_dict(), total_loss


def fix_bn(m):
    if m.__class__.__name__.find('BatchNorm') != -1:
        m.eval()