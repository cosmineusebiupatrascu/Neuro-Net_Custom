# -*- coding:utf-8 -*-
import os
import sys
sys.path.extend([os.path.abspath('.'), os.path.abspath('..')])

import json
import yaml
import torch
import random
import argparse
import warnings
import numpy as np
import torch.nn as nn
import torch.optim as opt
from types import SimpleNamespace
from tqdm.auto import tqdm
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, f1_score
from pretrained.data_loader import TorchDataset
from models.neuronet.model import NeuroNet, NeuroNetEncoderWrapper

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings(action='ignore')

random_seed = 777
np.random.seed(random_seed)
torch.manual_seed(random_seed)
random.seed(random_seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')


def load_config(config_path: str) -> SimpleNamespace:
    cfg = {}
    if config_path and os.path.exists(config_path):
        with open(config_path, 'r', encoding='utf-8') as f:
            cfg = yaml.safe_load(f) or {}

    ds = cfg.get('dataset', {})
    tr = cfg.get('train', {})
    lp = cfg.get('linear_prob', {})

    flat = {
        'ckpt_path': lp.get('ckpt_path', tr.get('ckpt_path', os.path.join('ckpt', 'HMC'))),
        'model_name': lp.get('model_name', tr.get('model_name', 'neuronet_hmc')),
        'n_fold': int(lp.get('n_fold', ds.get('n_fold', 0))),
        'epochs': int(lp.get('epochs', 100)),
        'batch_size': int(lp.get('batch_size', 128)),
        'lr': float(lp.get('lr', 5e-4)),
        'weight_decay': float(lp.get('weight_decay', 1e-4)),
        'num_classes': int(lp.get('num_classes', 5)),
        'dropout_p': float(lp.get('dropout_p', 0.5)),
        'data_scaler': bool(lp.get('data_scaler', ds.get('data_scaler', False))),
        'num_workers': int(lp.get('num_workers', 0)),
        'early_stopping': bool(lp.get('early_stopping', True)),
        'early_stopping_patience': int(lp.get('early_stopping_patience', 15)),
        'early_stopping_min_delta': float(lp.get('early_stopping_min_delta', 0.0)),
    }
    return SimpleNamespace(**flat)


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config_hmc.yaml', type=str, help='Calea catre fisierul YAML de configurare')
    parser.add_argument('--ckpt_path', default=None, type=str, help='Folderul radacina de checkpoint-uri (ex. ckpt/HMC)')
    parser.add_argument('--model_name', default=None, type=str, help='Numele experimentului (ex. neuronet_hmc)')
    parser.add_argument('--n_fold', default=None, type=int, help='Indexul fold-ului (ex. 0)')
    parser.add_argument('--epochs', default=None, type=int, help='Numarul maxim de epoci')
    parser.add_argument('--batch_size', default=None, type=int, help='Dimensiunea batch-ului')
    parser.add_argument('--lr', default=None, type=float, help='Learning rate')
    parser.add_argument('--patience', default=None, type=int, help='Early stopping patience')
    parser.add_argument('--num_workers', default=None, type=int, help='DataLoader num_workers (0 recomandat pe Windows)')
    cli_args = parser.parse_args()

    args = load_config(cli_args.config)
    if cli_args.ckpt_path is not None:
        args.ckpt_path = cli_args.ckpt_path
    if cli_args.model_name is not None:
        args.model_name = cli_args.model_name
    if cli_args.n_fold is not None:
        args.n_fold = cli_args.n_fold
    if cli_args.epochs is not None:
        args.epochs = cli_args.epochs
    if cli_args.batch_size is not None:
        args.batch_size = cli_args.batch_size
    if cli_args.lr is not None:
        args.lr = cli_args.lr
    if cli_args.patience is not None:
        args.early_stopping_patience = cli_args.patience
    if cli_args.num_workers is not None:
        args.num_workers = cli_args.num_workers
    return args


class HeadClassifier(nn.Module):
    def __init__(self, backbone_final_length: int, num_classes: int = 5, dropout_p: float = 0.5):
        super().__init__()
        self.backbone_final_length = backbone_final_length
        self.feature_num = self.backbone_final_length * 2
        self.dropout_p = dropout_p
        self.fc = nn.Sequential(
            nn.Linear(backbone_final_length, self.feature_num),
            nn.BatchNorm1d(self.feature_num),
            nn.ELU(),
            nn.Dropout(self.dropout_p),
            nn.Linear(self.feature_num, num_classes)
        )

    def forward(self, z):
        return self.fc(z)


class Classifier(nn.Module):
    def __init__(self, backbone: nn.Module, backbone_final_length: int, num_classes: int = 5, dropout_p: float = 0.5):
        super().__init__()
        self.backbone = self.freeze_backbone(backbone)
        self.head = HeadClassifier(
            backbone_final_length=backbone_final_length,
            num_classes=num_classes,
            dropout_p=dropout_p
        )
        self.fc = self.head.fc

    def forward(self, x):
        with torch.no_grad():
            z = self.backbone(x)
        return self.head(z)

    @staticmethod
    def freeze_backbone(backbone: nn.Module):
        backbone.eval()
        for param in backbone.parameters():
            param.requires_grad = False
        return backbone


class Trainer(object):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.exp_dir = os.path.join(self.args.ckpt_path, self.args.model_name, str(self.args.n_fold))
        self.ckpt_path = os.path.join(self.exp_dir, 'model', 'best_model.pth')

        if not os.path.exists(self.ckpt_path):
            raise FileNotFoundError(f"Nu s-a gasit checkpoint-ul de preantrenare: {self.ckpt_path}")

        self.ckpt = torch.load(self.ckpt_path, map_location='cpu', weights_only=False)
        hp = self.ckpt.get('hyperparameter', {})
        self.sfreq = int(hp.get('sfreq', 256))
        self.rfreq = int(hp.get('rfreq', 100))
        if 'data_scaler' in hp:
            self.args.data_scaler = bool(hp['data_scaler'])

        self.ft_paths = self.ckpt['paths']['ft_paths']
        self.eval_paths = self.ckpt['paths']['eval_paths']

        self.backbone, self.embed_dim = self.get_pretrained_backbone()
        self.backbone = self.backbone.to(device)
        self.head = HeadClassifier(
            backbone_final_length=self.embed_dim,
            num_classes=self.args.num_classes,
            dropout_p=self.args.dropout_p
        ).to(device)

        self.optimizer = opt.AdamW(self.head.parameters(), lr=self.args.lr, weight_decay=self.args.weight_decay)
        self.scheduler = opt.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=max(1, self.args.epochs))
        self.scaler = torch.amp.GradScaler('cuda', enabled=torch.cuda.is_available())
        self.criterion = nn.CrossEntropyLoss()
        self.history = self.init_history()

    @staticmethod
    def init_history():
        return {
            'epoch': [],
            'train_loss': [],
            'eval_loss': [],
            'eval_acc': [],
            'eval_mf1': [],
            'lr': [],
        }

    def save_plots(self):
        if not self.history['epoch']:
            return

        out_dir = os.path.join(self.exp_dir, 'linear_prob', 'plots')
        os.makedirs(out_dir, exist_ok=True)

        with open(os.path.join(out_dir, 'linear_prob_history.json'), 'w', encoding='utf-8') as f:
            json.dump(self.history, f, indent=2)

        epochs = self.history['epoch']
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

        axes[0].plot(epochs, self.history['train_loss'], marker='o', label='Train Loss')
        axes[0].plot(epochs, self.history['eval_loss'], marker='s', label='Eval Loss')
        axes[0].set_title('Loss Linear Probing')
        axes[0].set_xlabel('Epoca')
        axes[0].set_ylabel('Cross-Entropy Loss')
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()

        acc_pct = [v * 100.0 for v in self.history['eval_acc']]
        mf1_pct = [v * 100.0 for v in self.history['eval_mf1']]
        axes[1].plot(epochs, acc_pct, marker='o', label='Eval Accuracy (%)')
        axes[1].plot(epochs, mf1_pct, marker='s', label='Eval Macro-F1 (%)')
        axes[1].set_title('Metrici Evaluare (Linear Probing)')
        axes[1].set_xlabel('Epoca')
        axes[1].set_ylabel('Scor (%)')
        axes[1].grid(True, alpha=0.3)
        axes[1].legend()

        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, 'linear_prob_curves.png'), dpi=200)
        plt.close(fig)

    def _align_tensor_length(self, x: torch.Tensor) -> torch.Tensor:
        mp = self.ckpt['model_parameter']
        target_len = int(mp['fs']) * int(mp['second'])
        if x.shape[-1] < target_len:
            pad_len = target_len - x.shape[-1]
            x = torch.nn.functional.pad(x, (0, pad_len), mode='constant', value=0.0)
        elif x.shape[-1] > target_len:
            x = x[..., :target_len]
        return x

    def extract_latents(self, dataloader: DataLoader, desc: str = "Extract Latents"):
        self.backbone.eval()
        latents_list, labels_list = [], []

        with torch.no_grad():
            pbar = tqdm(dataloader, desc=desc, unit="batch", leave=False)
            for x, y in pbar:
                x = self._align_tensor_length(x).to(device, non_blocking=True)
                with torch.amp.autocast('cuda', dtype=torch.float16, enabled=torch.cuda.is_available()):
                    z = self.backbone(x)
                z_np = z.float().cpu().numpy()
                if z_np.ndim == 1:
                    z_np = np.expand_dims(z_np, axis=0)
                latents_list.append(z_np)
                labels_list.append(np.atleast_1d(y.numpy()))

        latents = torch.tensor(np.concatenate(latents_list, axis=0), dtype=torch.float32)
        labels = torch.tensor(np.concatenate(labels_list, axis=0), dtype=torch.long)
        return latents, labels

    def train(self):
        print(f'Checkpoint File Path : {self.ckpt_path}')
        print(f'Train (FT) Paths : {len(self.ft_paths)} | Eval Paths : {len(self.eval_paths)}')

        raw_train_dataset = TorchDataset(
            paths=self.ft_paths,
            sfreq=self.sfreq,
            rfreq=self.rfreq,
            scaler=self.args.data_scaler
        )
        raw_train_loader = DataLoader(
            dataset=raw_train_dataset,
            batch_size=self.args.batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=self.args.num_workers,
            pin_memory=torch.cuda.is_available()
        )

        raw_eval_dataset = TorchDataset(
            paths=self.eval_paths,
            sfreq=self.sfreq,
            rfreq=self.rfreq,
            scaler=self.args.data_scaler
        )
        raw_eval_loader = DataLoader(
            dataset=raw_eval_dataset,
            batch_size=self.args.batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=self.args.num_workers,
            pin_memory=torch.cuda.is_available()
        )

        print("Pre-calculare vectori latenti (o singura trecere prin backbone)...")
        train_z, train_y = self.extract_latents(raw_train_loader, desc="Latents Train")
        eval_z, eval_y = self.extract_latents(raw_eval_loader, desc="Latents Eval")
        print(f"Latenti extrasi -> Train: {tuple(train_z.shape)} | Eval: {tuple(eval_z.shape)}")

        latent_train_dataset = TensorDataset(train_z, train_y)
        drop_last_train = len(latent_train_dataset) > self.args.batch_size
        train_dataloader = DataLoader(
            dataset=latent_train_dataset,
            batch_size=self.args.batch_size,
            shuffle=True,
            drop_last=drop_last_train,
            num_workers=0,
            pin_memory=False
        )

        latent_eval_dataset = TensorDataset(eval_z, eval_y)
        eval_dataloader = DataLoader(
            dataset=latent_eval_dataset,
            batch_size=self.args.batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=0,
            pin_memory=False
        )

        best_head_state = {k: v.detach().cpu().clone() for k, v in self.head.state_dict().items()}
        best_mf1 = -1.0
        best_acc = 0.0
        best_pred, best_real = [], []
        epochs_no_improve = 0

        for epoch in range(self.args.epochs):
            self.head.train()
            epoch_train_loss = []

            for z, y in train_dataloader:
                self.optimizer.zero_grad()
                z = z.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)

                with torch.amp.autocast('cuda', dtype=torch.float16, enabled=torch.cuda.is_available()):
                    pred = self.head(z)
                    loss = self.criterion(pred, y)

                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()

                epoch_train_loss.append(float(loss.detach().cpu().item()))

            self.head.eval()
            epoch_test_loss = []
            epoch_real, epoch_pred = [], []

            with torch.no_grad():
                for z, y in eval_dataloader:
                    z = z.to(device, non_blocking=True)
                    y = y.to(device, non_blocking=True)

                    with torch.amp.autocast('cuda', dtype=torch.float16, enabled=torch.cuda.is_available()):
                        pred = self.head(z)
                        loss = self.criterion(pred, y)

                    pred_cls = pred.argmax(dim=-1)
                    epoch_real.extend(y.detach().cpu().numpy().tolist())
                    epoch_pred.extend(pred_cls.detach().cpu().numpy().tolist())
                    epoch_test_loss.append(float(loss.detach().cpu().item()))

            mean_train_loss = float(np.mean(epoch_train_loss)) if epoch_train_loss else 0.0
            mean_test_loss = float(np.mean(epoch_test_loss)) if epoch_test_loss else 0.0
            eval_acc = float(accuracy_score(y_true=epoch_real, y_pred=epoch_pred))
            eval_mf1 = float(f1_score(y_true=epoch_real, y_pred=epoch_pred, average='macro'))

            self.history['epoch'].append(epoch + 1)
            self.history['train_loss'].append(mean_train_loss)
            self.history['eval_loss'].append(mean_test_loss)
            self.history['eval_acc'].append(eval_acc)
            self.history['eval_mf1'].append(eval_mf1)
            self.history['lr'].append(float(self.optimizer.param_groups[0]['lr']))

            if eval_mf1 > (best_mf1 + self.args.early_stopping_min_delta):
                best_mf1 = eval_mf1
                best_acc = eval_acc
                best_head_state = {k: v.detach().cpu().clone() for k, v in self.head.state_dict().items()}
                best_pred, best_real = list(epoch_pred), list(epoch_real)
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1

            print(
                f"[Epoch] : {epoch + 1:03d}/{self.args.epochs:03d} 	 "
                f"[Train Loss] => {mean_train_loss:.4f} 	 "
                f"[Eval Loss] => {mean_test_loss:.4f} 	 "
                f"[Eval Acc] => {eval_acc * 100:.2f}% 	 "
                f"[Eval Macro-F1] => {eval_mf1 * 100:.2f}% 	 "
                f"[NoImprove] : {epochs_no_improve}/{self.args.early_stopping_patience}"
            )

            self.scheduler.step()

            if self.args.early_stopping and epochs_no_improve >= self.args.early_stopping_patience:
                print(
                    f"Early stopping la epoca {epoch + 1} "
                    f"(Best Acc: {best_acc * 100:.2f}%, Best Macro-F1: {best_mf1 * 100:.2f}%)."
                )
                break

        print(f"Finalizare Linear Probing -> Best Acc: {best_acc * 100:.2f}% | Best Macro-F1: {best_mf1 * 100:.2f}%")
        self.save_ckpt(best_head_state, best_pred, best_real, best_acc, best_mf1)
        self.save_plots()

    def save_ckpt(self, head_state, pred, real, best_acc, best_mf1):
        out_dir = os.path.join(self.exp_dir, 'linear_prob')
        os.makedirs(out_dir, exist_ok=True)

        full_model = Classifier(
            backbone=self.backbone.cpu(),
            backbone_final_length=self.embed_dim,
            num_classes=self.args.num_classes,
            dropout_p=self.args.dropout_p
        )
        full_model.head.load_state_dict(head_state)

        save_path = os.path.join(out_dir, 'best_model.pth')
        torch.save({
            'backbone_name': 'NeuroNet_LinearProb',
            'model_state': full_model.state_dict(),
            'head_state': head_state,
            'model_parameter': self.ckpt.get('model_parameter', {}),
            'hyperparameter': vars(self.args),
            'best_metrics': {'accuracy': best_acc, 'macro_f1': best_mf1},
            'result': {'real': real, 'pred': pred},
            'paths': {'train_paths': self.ft_paths, 'eval_paths': self.eval_paths}
        }, save_path)

    def get_pretrained_backbone(self):
        model_parameter = self.ckpt['model_parameter']
        pretrained_model = NeuroNet(**model_parameter)
        pretrained_model.load_state_dict(self.ckpt['model_state'])

        backbone = NeuroNetEncoderWrapper(
            fs=model_parameter['fs'],
            second=model_parameter['second'],
            time_window=model_parameter['time_window'],
            time_step=model_parameter['time_step'],
            frame_backbone=pretrained_model.frame_backbone,
            patch_embed=pretrained_model.autoencoder.patch_embed,
            encoder_block=pretrained_model.autoencoder.encoder_block,
            encoder_norm=pretrained_model.autoencoder.encoder_norm,
            cls_token=pretrained_model.autoencoder.cls_token,
            pos_embed=pretrained_model.autoencoder.pos_embed,
            final_length=pretrained_model.autoencoder.embed_dim
        )
        Classifier.freeze_backbone(backbone)
        return backbone, pretrained_model.autoencoder.embed_dim


if __name__ == '__main__':
    augments = get_args()
    trainer = Trainer(augments)
    trainer.train()