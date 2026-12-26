import os
import sys
sys.path.extend([os.path.abspath('.'), os.path.abspath('..')])

import mne
import yaml
import torch
import random
import shutil
import argparse
import warnings
import numpy as np
import torch.optim as opt
from types import SimpleNamespace
from models.utils import model_size
from sklearn.decomposition import PCA
from torch.utils.tensorboard import SummaryWriter
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from dataset.utils import split_train_test_val_subjects
from pretrained.data_loader import TorchDataset
from models.neuronet.model import NeuroNet
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm.auto import tqdm

warnings.filterwarnings(action='ignore')

random_seed = 777
np.random.seed(random_seed)
torch.manual_seed(random_seed)
random.seed(random_seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

mne.set_log_level(False)
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')


def load_config(config_path: str) -> SimpleNamespace:
    with open(config_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f) or {}

    ds = cfg.get('dataset', {})
    tr = cfg.get('train', {})
    md = cfg.get('model', {})

    flat = {
        # Dataset
        'base_path': ds.get('base_path', ''),
        'k_splits': int(ds.get('k_splits', 5)),
        'n_fold': int(ds.get('n_fold', 0)),
        'val_ratio': float(ds.get('val_ratio', 0.15)),
        'split_seed': int(ds.get('split_seed', 42)),
        'sfreq': int(ds.get('sfreq', 100)),
        'rfreq': int(ds.get('rfreq', 100)),
        'data_scaler': bool(ds.get('data_scaler', False)),
        # Train
        'train_epochs': int(tr.get('train_epochs', 30)),
        'train_warmup_epoch': int(tr.get('train_warmup_epoch', 100)),
        'train_base_learning_rate': float(tr.get('train_base_learning_rate', 1e-5)),
        'train_batch_size': int(tr.get('train_batch_size', 256)),
        'train_batch_accumulation': int(tr.get('train_batch_accumulation', 1)),
        'alpha': float(tr.get('alpha', 1.0)),
        'mask_ratio': float(tr.get('mask_ratio', 0.75)),
        'print_point': int(tr.get('print_point', 20)),
        'ckpt_path': tr.get('ckpt_path', os.path.join('ckpt', 'HMC')),
        'model_name': tr.get('model_name', 'neuronet_hmc'),
        # Model
        'second': int(md.get('second', 30)),
        'time_window': int(md.get('time_window', 3)),
        'time_step': float(md.get('time_step', 0.375)),
        'encoder_embed_dim': int(md.get('encoder_embed_dim', 512)),
        'encoder_heads': int(md.get('encoder_heads', 8)),
        'encoder_depths': int(md.get('encoder_depths', 4)),
        'decoder_embed_dim': int(md.get('decoder_embed_dim', 192)),
        'decoder_heads': int(md.get('decoder_heads', 8)),
        'decoder_depths': int(md.get('decoder_depths', 1)),
        'projection_hidden': list(md.get('projection_hidden', [1024, 512])),
        'temperature': float(md.get('temperature', 0.05)),
        'config_path': os.path.abspath(config_path),
        'early_stopping': bool(tr.get('early_stopping', True)),
        'early_stopping_patience': int(tr.get('early_stopping_patience', 10)),
        'early_stopping_min_delta': float(tr.get('early_stopping_min_delta', 1e-4)),
        'resume': bool(tr.get('resume', True)),
        'save_every_epochs': int(tr.get('save_every_epochs', 1)),
    }
    return SimpleNamespace(**flat)


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config_hmc.yaml', type=str, help='Calea catre fisierul YAML de configurare')
    cli_args = parser.parse_args()
    return load_config(cli_args.config)





class Trainer(object):
    def __init__(self, args):
        self.args = args
        self.model = NeuroNet(
            fs=args.rfreq, second=args.second, time_window=args.time_window, time_step=args.time_step,
            encoder_embed_dim=args.encoder_embed_dim, encoder_heads=args.encoder_heads, encoder_depths=args.encoder_depths,
            decoder_embed_dim=args.decoder_embed_dim, decoder_heads=args.decoder_heads,
            decoder_depths=args.decoder_depths, projection_hidden=args.projection_hidden,
            temperature=args.temperature
        ).to(device)
        print('Model Size : {0:.2f}MB'.format(model_size(self.model)))

        self.eff_batch_size = self.args.train_batch_size * self.args.train_batch_accumulation
        self.lr = self.args.train_base_learning_rate * self.eff_batch_size / 256
        self.optimizer = opt.AdamW(self.model.parameters(), lr=self.lr)
        self.train_paths, self.val_paths, self.eval_paths = self.data_paths()
        self.scheduler = opt.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=self.args.train_epochs)
        self.tensorboard_path = os.path.join(self.args.ckpt_path, self.args.model_name,
                                             str(self.args.n_fold), 'tensorboard')
        self.scaler = torch.amp.GradScaler('cuda', enabled=torch.cuda.is_available())
        self.history = self.init_history()

        if os.path.exists(self.tensorboard_path) and not (
                self.args.resume and os.path.exists(self.resume_ckpt_path())):
            shutil.rmtree(self.tensorboard_path)

        os.makedirs(self.tensorboard_path, exist_ok=True)
        self.tensorboard_writer = SummaryWriter(log_dir=self.tensorboard_path)

        print('Frame Size : {}'.format(self.model.num_patches))
        print('Learning Rate : {0}'.format(self.lr))
        print('Validation Paths : {0}'.format(len(self.val_paths)))
        print('Evaluation Paths : {0}'.format(len(self.eval_paths)))

    def init_history(self):
        return {
            'epoch': [],
            'train_total_loss': [],
            'train_recon_loss': [],
            'train_contrastive_loss': [],
            'train_contrastive_acc': [],
            'val_acc': [],
            'val_mf1': [],
            'lr': [],
        }

    def save_plots(self):
        if not self.history['epoch']:
            return

        out_dir = os.path.join(self.args.ckpt_path, self.args.model_name, str(self.args.n_fold), 'plots')
        os.makedirs(out_dir, exist_ok=True)

        # Salveaza si valorile brute in JSON pentru refolosire ulterioara
        with open(os.path.join(out_dir, 'metrics_history.json'), 'w', encoding='utf-8') as f:
            json.dump(self.history, f, indent=2)

        epochs = self.history['epoch']
        fig, axes = plt.subplots(2, 2, figsize=(13, 9))

        # 1. Total Loss (Train)
        axes[0, 0].plot(epochs, self.history['train_total_loss'], marker='o', label='Train Total Loss')
        axes[0, 0].set_title('Total Loss per Epoca')
        axes[0, 0].set_xlabel('Epoca')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].legend()

        # 2. Reconstruction vs Contrastive Loss (Train)
        axes[0, 1].plot(epochs, self.history['train_recon_loss'], marker='o', label='Reconstruction Loss')
        axes[0, 1].plot(epochs, self.history['train_contrastive_loss'], marker='s', label='Contrastive Loss')
        axes[0, 1].set_title('Componente Loss (SSL)')
        axes[0, 1].set_xlabel('Epoca')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].legend()

        # 3. Validation Accuracy & Macro-F1 (Linear Probing KNN)
        val_acc_pct = [v * 100.0 for v in self.history['val_acc']]
        val_mf1_pct = [v * 100.0 for v in self.history['val_mf1']]
        axes[1, 0].plot(epochs, val_acc_pct, marker='o', label='Val Accuracy (%)')
        axes[1, 0].plot(epochs, val_mf1_pct, marker='s', label='Val Macro-F1 (%)')
        axes[1, 0].set_title('Metrici Validare (Linear Probing)')
        axes[1, 0].set_xlabel('Epoca')
        axes[1, 0].set_ylabel('Scor (%)')
        axes[1, 0].grid(True, alpha=0.3)
        axes[1, 0].legend()

        # 4. Contrastive Accuracy (Train) & Learning Rate
        cl_acc_pct = [v * 100.0 for v in self.history['train_contrastive_acc']]
        axes[1, 1].plot(epochs, cl_acc_pct, marker='o', color='tab:green', label='Train Contrastive Acc (%)')
        axes[1, 1].set_title('Contrastive Accuracy (Train)')
        axes[1, 1].set_xlabel('Epoca')
        axes[1, 1].set_ylabel('Accuracy (%)')
        axes[1, 1].grid(True, alpha=0.3)
        axes[1, 1].legend()

        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, 'training_curves.png'), dpi=200)
        plt.close(fig)

    def resume_ckpt_path(self):
        return os.path.join(
            self.args.ckpt_path, self.args.model_name, str(self.args.n_fold), 'model', 'resume_ckpt.pth'
        )

    def save_resume_ckpt(self, epoch, total_step, best_model_state, best_score, epochs_no_improve):
        path = self.resume_ckpt_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        last_model_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
        torch.save({
            'epoch': epoch,
            'total_step': total_step,
            'model_state': last_model_state,
            'best_model_state': best_model_state,
            'best_score': best_score,
            'epochs_no_improve': epochs_no_improve,
            'optimizer_state': self.optimizer.state_dict(),
            'scheduler_state': self.scheduler.state_dict(),
            'history': self.history,
            'model_parameter': self._build_model_parameter(),
            'hyperparameter': vars(self.args),
            'paths': {'train_paths': self.train_paths, 'ft_paths': self.val_paths, 'eval_paths': self.eval_paths},
            'rng_state': {
                'python': random.getstate(),
                'numpy': np.random.get_state(),
                'torch': torch.get_rng_state(),
                'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            },
        }, path)

    def load_resume_ckpt(self):
        path = self.resume_ckpt_path()
        init_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
        if not (self.args.resume and os.path.exists(path)):
            return 0, 0, init_state, float('inf'), 0

        ckpt = torch.load(path, map_location=device, weights_only=False)
        self.model.load_state_dict(ckpt['model_state'])
        self.optimizer.load_state_dict(ckpt['optimizer_state'])
        self.scheduler.load_state_dict(ckpt['scheduler_state'])
        self.history = self.init_history()
        self.history = ckpt.get('history', self.init_history())

        rng = ckpt.get('rng_state')
        if rng:
            random.setstate(rng['python'])
            np.random.set_state(rng['numpy'])
            torch.set_rng_state(rng['torch'].cpu())
            if rng.get('cuda') is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all([s.cpu() for s in rng['cuda']])

        start_epoch = int(ckpt['epoch']) + 1
        best_loss = float(ckpt.get('best_score', float('inf')))
        print(
            f"Reluare antrenare fold {self.args.n_fold} de la epoca {start_epoch} (best train loss: {best_loss:.4f})")
        return (
            start_epoch,
            int(ckpt['total_step']),
            ckpt.get('best_model_state', init_state),
            best_loss,
            int(ckpt.get('epochs_no_improve', 0)),
        )

    def train(self):
        print('K-Fold : {}/{}'.format(self.args.n_fold + 1, self.args.k_splits))
        train_dataset = TorchDataset(paths=self.train_paths, sfreq=self.args.sfreq, rfreq=self.args.rfreq,
                                     scaler=self.args.data_scaler)
        train_dataloader = DataLoader(train_dataset, batch_size=self.args.train_batch_size, shuffle=True, drop_last=True,  num_workers=0)
        val_dataset = TorchDataset(paths=self.val_paths, sfreq=self.args.sfreq, rfreq=self.args.rfreq,
                                   scaler=self.args.data_scaler)
        val_dataloader = DataLoader(val_dataset, batch_size=self.args.train_batch_size, drop_last=False, num_workers=0)
        eval_dataset = TorchDataset(paths=self.eval_paths, sfreq=self.args.sfreq, rfreq=self.args.rfreq,
                                    scaler=self.args.data_scaler)
        eval_dataloader = DataLoader(eval_dataset, batch_size=self.args.train_batch_size, drop_last=False, num_workers=0)

        start_epoch, total_step, best_model_state, best_loss, epochs_no_improve = self.load_resume_ckpt()
        if start_epoch >= self.args.train_epochs:
            print(f"Fold-ul {self.args.n_fold} este deja complet ({start_epoch}/{self.args.train_epochs} epoci).")
            last_model_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
            self.save_ckpt(model_state=best_model_state, filename='best_model.pth', extra={'best_train_loss': best_loss})
            self.save_ckpt(model_state=last_model_state, filename='last_model.pth', extra={'epoch': start_epoch - 1, 'train_loss': best_loss})
            return

        epoch = start_epoch

        try:
            for epoch in range(start_epoch, self.args.train_epochs):
                step = 0
                self.model.train()
                self.optimizer.zero_grad()

                ep_total_loss, ep_recon_loss, ep_cl_loss, ep_cl_acc = 0.0, 0.0, 0.0, 0.0

                pbar = tqdm(
                    train_dataloader,
                    desc=f"Epoch {epoch:03d}/{self.args.train_epochs - 1:03d}",
                    unit="batch",
                    leave=True,
                )

                for x, _ in pbar:
                    x = x.to(device)
                    with torch.amp.autocast('cuda', dtype=torch.float16, enabled=torch.cuda.is_available()):
                        recon_loss, contrastive_loss, (cl_labels, cl_logits) = self.model(
                            x, mask_ratio=self.args.mask_ratio
                        )
                        loss = recon_loss + self.args.alpha * contrastive_loss
                    self.scaler.scale(loss).backward()

                    cl_acc_val = float(self.compute_metrics(cl_logits, cl_labels).item())
                    ep_total_loss += float(loss.item())
                    ep_recon_loss += float(recon_loss.item())
                    ep_cl_loss += float(contrastive_loss.item())
                    ep_cl_acc += cl_acc_val

                    if (step + 1) % self.args.train_batch_accumulation == 0:
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                        self.optimizer.zero_grad()

                    pbar.set_postfix({
                        "loss": f"{loss.item():.4f}",
                        "rec": f"{recon_loss.item():.4f}",
                        "cl": f"{contrastive_loss.item():.4f}",
                        "cl_acc": f"{cl_acc_val * 100:.1f}%",
                    })

                    if (total_step + 1) % self.args.print_point == 0:
                        tqdm.write(
                            '[Epoch] : {0:03d}  [Step] : {1:06d}  '
                            '[Reconstruction Loss] : {2:02.4f}  [Contrastive Loss] : {3:02.4f}  '
                            '[Total Loss] : {4:02.4f}  [Contrastive Acc] : {5:02.4f}'.format(
                                epoch, total_step + 1, recon_loss, contrastive_loss, loss,
                                cl_acc_val
                            )
                        )

                    self.tensorboard_writer.add_scalar('Reconstruction Loss', recon_loss, total_step)
                    self.tensorboard_writer.add_scalar('Contrastive loss', contrastive_loss, total_step)
                    self.tensorboard_writer.add_scalar('Total loss', loss, total_step)

                    step += 1
                    total_step += 1

                if step % self.args.train_batch_accumulation != 0:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad()

                n_batches = max(1, step)
                mean_total_loss = ep_total_loss / n_batches
                val_acc, val_mf1 = self.linear_probing(val_dataloader, eval_dataloader)

                self.history['epoch'].append(epoch)
                self.history['train_total_loss'].append(float(mean_total_loss))
                self.history['train_recon_loss'].append(ep_recon_loss / n_batches)
                self.history['train_contrastive_loss'].append(ep_cl_loss / n_batches)
                self.history['train_contrastive_acc'].append(ep_cl_acc / n_batches)
                self.history['val_acc'].append(float(val_acc))
                self.history['val_mf1'].append(float(val_mf1))
                self.history['lr'].append(float(self.optimizer.param_groups[0]['lr']))

                if mean_total_loss < (best_loss - self.args.early_stopping_min_delta):
                    best_model_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
                    best_loss = float(mean_total_loss)
                    epochs_no_improve = 0
                else:
                    epochs_no_improve += 1

                print('[Epoch] : {0:03d} \t [Train Loss] : {1:.4f} \t [Best Train Loss] : {2:.4f} \t '
                      '[Val Acc] : {3:2.4f}% \t [Val Macro-F1] : {4:2.4f}% \t [NoImprove] : {5}/{6}\n'.format(
                    epoch, mean_total_loss, best_loss, val_acc * 100, val_mf1 * 100,
                    epochs_no_improve, self.args.early_stopping_patience))
                self.tensorboard_writer.add_scalar('Epoch Train Total Loss', mean_total_loss, total_step)
                self.tensorboard_writer.add_scalar('Validation Accuracy', val_acc, total_step)
                self.tensorboard_writer.add_scalar('Validation Macro-F1', val_mf1, total_step)

                self.scheduler.step()

                last_model_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
                if (epoch + 1) % max(1, self.args.save_every_epochs) == 0:
                    self.save_resume_ckpt(epoch, total_step, best_model_state, best_loss, epochs_no_improve)
                    self.save_ckpt(model_state=last_model_state, filename='last_model.pth',
                                   extra={'epoch': epoch, 'train_loss': float(mean_total_loss)})

                if self.args.early_stopping and epochs_no_improve >= self.args.early_stopping_patience:
                    print(f'Early stopping la epoca {epoch} (best train loss: {best_loss:.4f}).')
                    break

        except KeyboardInterrupt:
            print(f"\nAntrenarea intrerupta la epoca {epoch}. Se salveaza checkpoint-urile...")
            prev_completed_epoch = max(-1, epoch - 1)
            last_train_loss = self.history['train_total_loss'][-1] if self.history['train_total_loss'] else best_loss
            last_model_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
            self.save_resume_ckpt(prev_completed_epoch, total_step, best_model_state, best_loss, epochs_no_improve)
            self.save_ckpt(model_state=best_model_state, filename='best_model.pth', extra={'best_train_loss': best_loss})
            self.save_ckpt(model_state=last_model_state, filename='last_model.pth',
                           extra={'epoch': prev_completed_epoch, 'train_loss': float(last_train_loss)})
            self.save_plots()
            self.tensorboard_writer.close()
            raise

        last_model_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
        final_train_loss = self.history['train_total_loss'][-1] if self.history['train_total_loss'] else best_loss
        last_epoch_idx = self.history['epoch'][-1] if self.history['epoch'] else max(-1, epoch)
        self.save_ckpt(model_state=best_model_state, filename='best_model.pth', extra={'best_train_loss': best_loss})
        self.save_ckpt(model_state=last_model_state, filename='last_model.pth',
                       extra={'epoch': last_epoch_idx, 'train_loss': float(final_train_loss)})
        self.save_plots()
        self.tensorboard_writer.close()

    def linear_probing(self, val_dataloader, eval_dataloader):
        self.model.eval()
        train_x, train_y = self.get_latent_vector(val_dataloader)
        test_x, test_y = self.get_latent_vector(eval_dataloader)

        n_comp = min(50, train_x.shape[0], train_x.shape[1]) if len(train_x) > 0 else 1
        pca = PCA(n_components=n_comp)
        train_x = pca.fit_transform(train_x)
        test_x = pca.transform(test_x)

        clf = KNeighborsClassifier()
        clf.fit(train_x, train_y)

        out = clf.predict(test_x)
        acc = accuracy_score(test_y, out)
        mf1 = f1_score(test_y, out, average='macro')
        self.model.train()
        return acc, mf1

    def get_latent_vector(self, dataloader):
        total_x, total_y = [], []
        with torch.no_grad():
            for x, y in dataloader:
                x = x.to(device)
                latent = self.model.forward_latent(x)
                latent_np = latent.detach().cpu().numpy()
                if latent_np.ndim == 1:
                    latent_np = np.expand_dims(latent_np, axis=0)
                total_x.append(latent_np)
                total_y.append(np.atleast_1d(y.numpy()))
        return np.concatenate(total_x, axis=0), np.concatenate(total_y, axis=0)

    def _build_model_parameter(self):
        return {
            'fs': self.args.rfreq, 'second': self.args.second,
            'time_window': self.args.time_window, 'time_step': self.args.time_step,
            'encoder_embed_dim': self.args.encoder_embed_dim, 'encoder_heads': self.args.encoder_heads,
            'encoder_depths': self.args.encoder_depths,
            'decoder_embed_dim': self.args.decoder_embed_dim, 'decoder_heads': self.args.decoder_heads,
            'decoder_depths': self.args.decoder_depths,
            'projection_hidden': self.args.projection_hidden, 'temperature': self.args.temperature
        }

    def save_ckpt(self, model_state, filename='best_model.pth', extra=None):
        ckpt_dir = os.path.join(self.args.ckpt_path, self.args.model_name, str(self.args.n_fold), 'model')
        os.makedirs(ckpt_dir, exist_ok=True)

        payload = {
            'model_name': 'NeuroNet',
            'model_state': model_state,
            'model_parameter': self._build_model_parameter(),
            'hyperparameter': vars(self.args),
            'paths': {'train_paths': self.train_paths, 'ft_paths': self.val_paths, 'eval_paths': self.eval_paths}
        }
        if isinstance(extra, dict):
            payload.update(extra)

        torch.save(payload, os.path.join(ckpt_dir, filename))

    def data_paths(self):
        kf = split_train_test_val_subjects(
            base_path=self.args.base_path,
            n_splits=self.args.k_splits,
            val_ratio=self.args.val_ratio,
            seed=self.args.split_seed
        )
        paths = kf[self.args.n_fold]
        return paths['train_paths'], paths['ft_paths'], paths['eval_paths']

    @staticmethod
    def compute_metrics(output, target):
        output = output.argmax(dim=-1)
        return torch.mean(torch.eq(target, output).to(torch.float32))


if __name__ == '__main__':
    augments = get_args()
    trainer = Trainer(augments)
    trainer.train()