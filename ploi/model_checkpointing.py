import os
import torch
from dataclasses import dataclass
from typing import Dict, List, Optional, Any
from collections import OrderedDict
import heapq
import hashlib
from pathlib import Path
import logging
from datetime import datetime
import json

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

@dataclass
class ModelCheckpoint:
    """Class to store model checkpoint information"""
    epoch: int
    validation_loss: float
    training_loss: float
    combined_loss: float
    save_path: str
    hyperparameters: Dict
    #ignore_defaults : Dict[str, Any] = None

    def to_dict(self) -> Dict:
        """Convert checkpoint to dictionary for serialization"""
        return {
            'epoch': self.epoch,
            'validation_loss': self.validation_loss,
            'training_loss': self.training_loss,
            'combined_loss': self.combined_loss,
            'save_path': self.save_path,
            'hyperparameters': self.hyperparameters,
            #'ignore_defaults' : self.ignore_defaults
        }

    @classmethod
    def from_dict(cls, data: Dict) -> 'ModelCheckpoint':
        """Create checkpoint from dictionary"""
        return cls(**data)

# 'periodic' is not loss-ranked: see save_checkpoint.
METRICS = ['validation', 'training', 'combined', 'periodic']


class ModelManager:
    """Model manager for saving and loading best models with persistent tracking"""

    def __init__(self,
                 base_dir: str,
                 max_checkpoints_per_metric: int = 2,
                 hyperparameters: Dict = None,
                 train_env_name: str = None,
                 seed: int = None,
                 ignore_defaults: Dict[str, Any] = None,
                 periodic_every: int = 0,
                 max_periodic: int = 12):
        """
        Initialize the model manager

        Args:
            base_dir: Base directory for model storage
            max_checkpoints_per_metric: Number of best models to keep per metric
            periodic_every: If > 0, also snapshot every N epochs regardless of
                loss, into the 'periodic' metric (0 disables).
            max_periodic: Cap on retained periodic snapshots; the LATEST are
                dropped first, because the loss-ranked metrics already keep
                those and the early epochs are what zero-shot transfer needs.
        """
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.max_checkpoints = max_checkpoints_per_metric
        self.periodic_every = periodic_every
        self.max_periodic = max_periodic
        self.best_models: Dict[str, Dict] = {}  # config_hash -> metric_type -> checkpoints
        self.hyperparameters = hyperparameters
        self.ignore_defaults = ignore_defaults
        #self.tracking_file = self.base_dir / "model_tracking.json"
        # Kept for diagnostics: these two pick the DIRECTORY, while the `seed`
        # passed to save_checkpoint/get_best_model_info (hardcoded 42 on both
        # sides) only picks the config hash inside it. Comparing the wrong one
        # against a directory's config_info.json reports a phantom mismatch.
        self._dir_train_env_name = train_env_name
        self._dir_seed = seed
        self.model_dir = self._get_model_dir(train_env_name, seed )
        self.tracking_file = self.model_dir / "model_tracking.json"
        
        # Load existing tracking data
        self._load_tracking_data()
    
    @staticmethod
    def get_config_hash_old(train_env_name: str, seed: int, hyperparameters: Dict) -> str:
        """Generate hash for internal tracking"""
        config_str = (f"{train_env_name}_{seed}_" + 
                     '_'.join(f"{k}_{v}" for k, v in sorted(hyperparameters.items()) if k != 'g_node' or k =='g_node' and v == False))
        return hashlib.md5(config_str.encode()).hexdigest()[:10]

    @staticmethod
    def get_config_hash(train_env_name: str, seed: int, hyperparameters: Dict[str, Any], 
                   ignore_defaults: Dict[str, Any] = None) -> str:
        """
        Generate hash for internal tracking
        
        Args:
            train_env_name: Training environment name
            seed: Random seed
            hyperparameters: Dictionary of hyperparameters
            ignore_defaults: Dictionary of param_name: default_value pairs to ignore when at default
        
        Returns:
            Hash string based on config
        """
        # Default to empty dict if None
        ignore_defaults = ignore_defaults or {}
        
        # Filter out parameters that are at their default values
        filtered_params = {
            k: v for k, v in sorted(hyperparameters.items())
            if k not in ignore_defaults or v != ignore_defaults[k]
        }
        
        # Generate the config string
        config_str = (f"{train_env_name}_{seed}_" +
                    '_'.join(f"{k}_{v}" for k, v in filtered_params.items()))
        
        return hashlib.md5(config_str.encode()).hexdigest()[:10]

    @staticmethod
    def get_readable_folder_name_old(train_env_name: str, seed: int, hyperparameters: Dict) -> str:
        """Generate readable folder name from configuration"""
        # Start with environment and seed
        folder_name = f"{train_env_name}_seed{seed}"
        
        # Add important hyperparameters
        param_strs = []
        for k, v in sorted(hyperparameters.items()):
            if isinstance(v, float):
                # Format floating point numbers nicely
                param_str = f"{k}{v:.0e}" if v < 0.01 else f"{k}{v}"
            else:
                if k == 'g_node' : 
                    if v is True :
                        continue
                param_str = f"{k}{v}"
            param_strs.append(param_str)
        
        if param_strs:
            folder_name += "_" + "_".join(param_strs)
        
        # Clean up any characters that might cause issues
        folder_name = "".join(c if c.isalnum() or c in "_-" else "_" for c in folder_name)
        return folder_name

    @staticmethod
    def get_readable_folder_name(train_env_name: str, seed: int, hyperparameters: Dict[str, Any],
                            ignore_defaults: Dict[str, Any] = None) -> str:
        """
        Generate readable folder name from configuration
        
        Args:
            train_env_name: Training environment name
            seed: Random seed
            hyperparameters: Dictionary of hyperparameters
            ignore_defaults: Dictionary of param_name: default_value pairs to ignore when at default
        
        Returns:
            Formatted folder name
        """
        # Default to empty dict if None
        ignore_defaults = ignore_defaults or {}
        
        # Start with environment and seed
        folder_name = f"{train_env_name}_seed{seed}"
        
        # Add hyperparameters, skipping those at default values
        param_strs = []
        for k, v in sorted(hyperparameters.items()):
            # Skip if this parameter is at its default value
            if k in ignore_defaults and v == ignore_defaults[k]:
                continue
                
            # Format the parameter value
            if isinstance(v, float):
                # Format floating point numbers nicely
                param_str = f"{k}{v:.0e}" if v < 0.01 else f"{k}{v}"
            else:
                param_str = f"{k}{v}"
                
            param_strs.append(param_str)
        
        # Add parameters to folder name
        if param_strs:
            folder_name += "_" + "_".join(param_strs)
        
        # Clean up any characters that might cause issues
        folder_name = "".join(c if c.isalnum() or c in "_-" else "_" for c in folder_name)

        # A name past the filesystem's 255-byte limit (13-domain MULTI- keys,
        # configs/p3_*) keeps everything but the domain list, which becomes
        # its count + hash; the full name stays in config_info.json. Names
        # that fit are unchanged, so no existing directory moves.
        if len(folder_name.encode()) > 255 and train_env_name.startswith("MULTI-"):
            import hashlib
            n = train_env_name.count("-")
            short = f"MULTI{n}-" + hashlib.sha1(train_env_name.encode()).hexdigest()[:12]
            folder_name = short + folder_name[len(train_env_name):]
        return folder_name
    
    def _get_model_dir(self, train_env_name: str, seed: int ) -> Path:
        """Get directory for specific configuration"""
        folder_name = self.get_readable_folder_name(train_env_name, seed,self.hyperparameters, self.ignore_defaults)
        model_dir = self.base_dir / folder_name
        model_dir.mkdir(exist_ok=True)
        
        # Save hyperparameter info
        self._save_config_info(model_dir, train_env_name, seed)#, self.hyperparameters)
        return model_dir
    
    def _save_config_info(self, model_dir: Path, train_env_name: str, 
                         seed: int):#, hyperparameters: Dict):
        """Save configuration information in the model directory"""
        info_file = model_dir / "config_info.json"
        info = {
            "train_env_name": train_env_name,
            "seed": seed,
            "hyperparameters": self.hyperparameters,
            "config_hash": self.get_config_hash(train_env_name, seed, self.hyperparameters, self.ignore_defaults),
            "last_updated": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        
        with open(info_file, 'w') as f:
            json.dump(info, f, indent=2)
    
    def _load_tracking_data(self):
        """Load best models tracking data from disk"""
        if self.tracking_file.exists():
            try:
                with open(self.tracking_file, 'r') as f:
                    tracking_data = json.load(f)
                
                # Reconstruct best_models dictionary
                for config_hash, metrics in tracking_data.items():
                    self.best_models[config_hash] = {m: [] for m in METRICS}

                    for metric, checkpoints in metrics.items():
                        if metric not in self.best_models[config_hash]:
                            continue
                        for ckpt_data in checkpoints:
                            checkpoint = ModelCheckpoint.from_dict(ckpt_data['checkpoint'])
                            loss = ckpt_data['loss']
                            heapq.heappush(self.best_models[config_hash][metric],
                                         (loss, checkpoint))
                
                logger.info(f"Loaded tracking data for {len(self.best_models)} configurations")
            except Exception as e:
                logger.error(f"Error loading tracking data: {e}")
                self.best_models = {}
    
    def _save_tracking_data(self):
        """Save best models tracking data to disk"""
        try:
            tracking_data = {}
            for config_hash, metrics in self.best_models.items():
                tracking_data[config_hash] = {
                    metric: [{'loss': loss, 'checkpoint': ckpt.to_dict()}
                             for loss, ckpt in sorted(metrics.get(metric, []),
                                                      key=lambda item: item[0])]
                    for metric in METRICS
                }
            
            with open(self.tracking_file, 'w') as f:
                json.dump(tracking_data, f, indent=2)
            
            logger.debug("Saved tracking data successfully")
        except Exception as e:
            logger.error(f"Error saving tracking data: {e}")
    
    def _initialize_best_models(self, config_hash: str):
        """Initialize tracking for a new configuration"""
        if config_hash not in self.best_models:
            self.best_models[config_hash] = {m: [] for m in METRICS}
        for metric in METRICS:
            self.best_models[config_hash].setdefault(metric, [])
    
    def _update_best_models(self, checkpoint: ModelCheckpoint, 
                          config_hash: str) -> List[str]:
        """Update best models tracking"""
        metrics_updated = []
        
        # Update validation loss models
        if self._update_metric_models(checkpoint, 
                                    self.best_models[config_hash]['validation'],
                                    lambda x: -x.validation_loss):
            metrics_updated.append('validation')
        
        # Update training loss models
        if self._update_metric_models(checkpoint, 
                                    self.best_models[config_hash]['training'],
                                    lambda x: -x.training_loss):
            metrics_updated.append('training')
        
        # Update combined loss models
        if self._update_metric_models(checkpoint, 
                                    self.best_models[config_hash]['combined'],
                                    lambda x: -x.combined_loss):
            metrics_updated.append('combined')
        
        return metrics_updated
    
    def _update_periodic(self, checkpoint: ModelCheckpoint,
                         config_hash: str) -> bool:
        """Retain an every-N-epochs snapshot, EARLIEST first.

        Loss-ranked slots cannot hold an early epoch: the loss keeps falling,
        so the survivors are always from the tail of the run. Zero-shot
        transfer peaks long before that (measured: E190 100% -> E500 3.3% on
        held-out Visitall), so the epochs worth testing are exactly the ones
        loss ranking discards. Keyed by epoch, capped by dropping the LATEST,
        which the loss-ranked metrics already cover.
        """
        bucket = self.best_models[config_hash]['periodic']
        bucket.append((float(checkpoint.epoch), checkpoint))
        bucket.sort(key=lambda item: item[0])
        del bucket[self.max_periodic:]
        return any(c is checkpoint for _, c in bucket)

    def _update_metric_models(self, checkpoint: ModelCheckpoint,
                            model_list: List, 
                            key_func) -> bool:
        """Update models for a specific metric"""
        key_value = key_func(checkpoint)
        
        # Check if this would be among the best
        if len(model_list) >= self.max_checkpoints:
            worst_key = model_list[0][0]
            if key_value <= worst_key:
                return False
        
        # Add new checkpoint
        heapq.heappush(model_list, (key_value, checkpoint))
        
        # Keep only the best ones
        while len(model_list) > self.max_checkpoints:
            heapq.heappop(model_list)
        
        return True
    
    def save_checkpoint(self, 
                       model: torch.nn.Module,
                       optimizer: torch.optim.Optimizer,
                       epoch: int,
                       train_env_name: str,
                       seed: int,
                       #hyperparameters: Dict,
                       losses: Dict[str, float]) -> str:
        """Save model checkpoint if it's among the best"""
        # Get config hash and model directory
        config_hash = self.get_config_hash(train_env_name, seed, self.hyperparameters, self.ignore_defaults)
        
        # Initialize tracking if needed
        self._initialize_best_models(config_hash)
        
        # Generate save path
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_path = str(self.model_dir / f"model_e{epoch}_{timestamp}.pt")
        
        # Create checkpoint object
        checkpoint = ModelCheckpoint(
            epoch=epoch,
            validation_loss=losses['val'],
            training_loss=losses['train'],
            combined_loss=losses['val'] + losses['train'],
            save_path=save_path,
            hyperparameters=self.hyperparameters
        )
        
        # Update best models tracking
        metrics_updated = self._update_best_models(checkpoint, config_hash)

        # epoch > 0: an untrained snapshot is never worth a test slot, and
        # periodic is ordered earliest-first so epoch 0 would always be taken.
        if self.periodic_every > 0 and epoch > 0 and epoch % self.periodic_every == 0:
            if self._update_periodic(checkpoint, config_hash):
                metrics_updated.append('periodic')

        if metrics_updated:
            # Save model state
            state_save = {
                'state_dict': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'epoch': epoch,
                'hyperparameters':self.hyperparameters,
                'losses': losses
            }
            torch.save(state_save, save_path)
            
            # Save tracking data
            self._save_tracking_data()
            
            logger.info(f"Saved new best model for metrics: {', '.join(metrics_updated)}")
            #logger.info(f"Model saved to: {save_path}")
        
        return save_path
    
    def _explain_missing_tracking(self):
        """Say WHICH directory was looked in, and which trained one is closest.

        The checkpoint key is a dozen values wide (§1.4 contract 8), and a
        single one moving - a featurization change shifting `nf`/`ef`, a
        different `d`, a stale `--ablation` - silently sends a `--mode test`
        run to a fresh empty directory. The old message ("No tracking file
        found") named neither the directory nor the mismatch, so the answer
        cost a manual diff of two config_info.json files every time.

        Every directory that has ever trained carries a config_info.json with
        the exact hyperparameter dict it was keyed by, so the differing keys
        can be read off directly.
        """
        logger.warning("No tracking file found: %s", self.tracking_file)

        want = dict(self.hyperparameters or {})
        want['(train_env_name)'] = self._dir_train_env_name
        want['(seed)'] = self._dir_seed

        candidates = []
        try:
            for d in sorted(self.base_dir.iterdir()):
                if not (d / "model_tracking.json").exists():
                    continue           # never trained; often one of these stubs
                try:
                    with open(d / "config_info.json") as f:
                        info = json.load(f)
                except (OSError, ValueError):
                    continue
                have = dict(info.get('hyperparameters') or {})
                have['(train_env_name)'] = info.get('train_env_name')
                have['(seed)'] = info.get('seed')
                diff = {k: (want.get(k), have.get(k))
                        for k in set(want) | set(have)
                        if want.get(k) != have.get(k)}
                candidates.append((len(diff), d.name, diff))
        except OSError:
            return

        if not candidates:
            logger.warning("  no trained model directory exists under %s",
                           self.base_dir)
            return

        candidates.sort(key=lambda c: c[0])
        logger.warning("  closest trained directories (differing keys, "
                       "wanted -> found):")
        for n_diff, name, diff in candidates[:3]:
            logger.warning("    [%d] %s", n_diff, name)
            for k, (w, h) in sorted(diff.items()):
                logger.warning("         %-18s %r -> %r", k, w, h)

    def get_best_model_info(self,
                           train_env_name: str,
                           seed: int,
                           hyperparameters: Dict,
                           ignore_defaults: Dict[str, Any] = None 
                           ) -> Dict[str, List[Dict]]:
        """Get information about best models for a configuration"""
        if not self.tracking_file.exists():
            self._explain_missing_tracking()
            return {}
        
        try:
            with open(self.tracking_file, 'r') as f:
                tracking_data = json.load(f)
            
            config_hash = self.get_config_hash(train_env_name, seed, hyperparameters, ignore_defaults)
            
            if config_hash not in tracking_data:
                logger.warning(f"No models found for configuration {config_hash}")
                return {}
            
            info = {}
            for metric in METRICS:
                # 'periodic' is keyed by epoch, so sorting by 'loss' already
                # yields earliest-first -- the order worth testing.
                info[metric] = [
                    {
                        'epoch': ckpt['checkpoint']['epoch'],
                        'validation_loss': ckpt['checkpoint']['validation_loss'],
                        'training_loss': ckpt['checkpoint']['training_loss'],
                        'combined_loss': ckpt['checkpoint']['combined_loss'],
                        'save_path': ckpt['checkpoint']['save_path']
                    }
                    for ckpt in sorted(tracking_data[config_hash].get(metric, []),
                                     key=lambda x: x['loss'])
                ]
            
            return info
        except Exception as e:
            logger.error(f"Error reading tracking data: {e}")
            return {}
    
    def load_best_models(self,
                        train_env_name: str,
                        seed: int,
                        hyperparameters: Dict,
                        metric: str = 'validation',
                        device: str = "cuda:0",
                        ignore_defaults: Dict[str, Any] = None ,
                        ) -> List[Dict]:
        """Load best models for a configuration"""
        model_info = self.get_best_model_info(train_env_name, seed, hyperparameters, ignore_defaults)
        
        if not model_info or metric not in model_info:
            return []
        
        results = []
        for model in model_info[metric]:
            try:
                #Use local paths only
                path_end = model['save_path'].split("/")[-3:]
                path_end = "/".join(path_end)
                base_dir = os.getcwd()
                model['save_path'] = os.path.join(base_dir, path_end)

                if not os.path.exists(model['save_path']):
                    logger.warning(f"Model file not found: {model['save_path']}")
                    continue
                    
                state_dict = torch.load(model['save_path'], map_location=device)['state_dict']
                results.append({
                    'epoch': model['epoch'],
                    'state_dict': state_dict,
                    'validation_loss': model['validation_loss'],
                    'training_loss': model['training_loss'],
                    'combined_loss': model['combined_loss'],
                    'save_path': model['save_path']
                })
                
                #logger.info(f"Successfully loaded model from epoch {model['epoch']}")
            except Exception as e:
                logger.error(f"Error loading model from {model['save_path']}: {e}")
                continue
        
        return results
    
    def get_all_saved_configs(self) -> List[Dict]:
        """Get information about all saved configurations"""
        try:
            if not self.tracking_file.exists():
                logger.warning("No tracking file found")
                return []
                
            with open(self.tracking_file, 'r') as f:
                tracking_data = json.load(f)
            
            configs = []
            for config_hash, metrics in tracking_data.items():
                sample_checkpoint = metrics['validation'][0]['checkpoint']
                configs.append({
                    'config_hash': config_hash,
                    'hyperparameters': sample_checkpoint['hyperparameters'],
                    'num_models': {
                        metric: len(checkpoints) 
                        for metric, checkpoints in metrics.items()
                    }
                })
            
            return configs
        except Exception as e:
            logger.error(f"Error reading tracking data: {e}")
            return []