import json
from typing import Literal, Optional, List, Dict

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from omegaconf import OmegaConf
from safetensors import safe_open
from sklearn.base import BaseEstimator
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, PowerTransformer, QuantileTransformer
from sklearn.utils.validation import check_is_fitted

from .model import TabDPTModel
from .utils import FAISS, convert_to_torch_tensor, Log1pScaler, generate_random_permutation

# Constants for model caching and download
_VERSION = "1_1"
_MODEL_NAME = f"tabdpt{_VERSION}.safetensors"
_HF_REPO_ID = "Layer6/TabDPT"
CPU_INF_BATCH = 16


import logging

# ... imports ...

logger = logging.getLogger(__name__)

class TabDPTEstimator(BaseEstimator):
    @staticmethod
    def download_weights() -> str:
        # ... (unchanged)
        path = hf_hub_download(
            repo_id=_HF_REPO_ID,
            filename=_MODEL_NAME,
        )
        return path

    def __init__(
        self,
        mode: Literal["cls", "reg"],
        inf_batch_size: int = 512,
        normalizer: Optional[Literal["standard", "minmax", "robust", "power", "quantile-uniform", "quantile-normal", "log1p"]] 
            = "standard",
        missing_indicators: bool = False,
        clip_sigma: float = 4.,
        feature_reduction: Literal["pca", "subsample"] = "pca",
        faiss_metric: Literal["l2", "ip"] = "l2",
        faiss_index_factory: Optional[str] = None,
        device: Optional[str] = None,
        use_flash: bool = True,
        compile: bool = True,
        model_weight_path: Optional[str] = None,
    ):
        """
        Initializes the TabDPT Estimator
        Args:
            ...
            faiss_index_factory: Optional string to specify FAISS index type (e.g. "IVF100,Flat")
            ...
        """
        # ... (rest of init)
        self.mode = mode
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.inf_batch_size = inf_batch_size if self.device == "cuda" else min(inf_batch_size, CPU_INF_BATCH)
        self.use_flash = use_flash and self.device == "cuda"
        self.missing_indicators = missing_indicators
        self.faiss_index_factory = faiss_index_factory
        # ...
        """
        Initializes the TabDPT Estimator
        Args:
            mode: Defines what mode the estimator is
                "cls" is classification, "reg" is regression
            inf_batch_size: The batch size for inferencing
            normalizer: Specifies normalization used for preprocessing before retrieval. Note that
                the model performs additional normalization in its forward function. By default the
                scikit-learn StandardScaler is used, which matches model training. Other options are:
                - "minmax": scikit-learn MinMaxScaler(feature_range=(-1,1))
                - "robust": scikit-learn RobustScaler()
                - "power": scikit-learn PowerTransformer()
                - "quantile-uniform": scikit-learn QuantileTransformer(output_distribution="uniform"), rescaled to (-1,1)
                - "quantile-normal": scikit-learn QuantileTransformer(output_distribution="normal")
                - "log1p": sign(X) * log(1 + abs(X))
                - None: no normalization
            missing_indicators: If True, adds an additional binary column for each feature with
                missing values indicating their position.
            clip_sigma: n*sigma used for outlier clipping
            feature_reduction: Method used to reduce the number of features when over the model's
                limit, either "pca" or "subsample"
            faiss_metric: Distance used for retrieval, either "l2" or "ip"
            device: Specifies the computational device (e.g., CPU, GPU)
                Identical to https://docs.pytorch.org/docs/stable/generated/torch.cuda.device.html
            use_flash: Specifies whether to use flash attention or not
            compile: Specifies whether to compile the model with torch before inference
            model_weight_path: path on file system specifying the model weights
                If no path is specified, then the model weights are downloaded from HuggingFace

        """
        self.mode = mode
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.inf_batch_size = inf_batch_size if self.device == "cuda" else min(inf_batch_size, CPU_INF_BATCH)
        self.use_flash = use_flash and self.device == "cuda"
        self.missing_indicators = missing_indicators

        if model_weight_path:
            self.path = model_weight_path
        else:
            self.path = self.download_weights()

        with safe_open(self.path, framework="pt", device=self.device) as f:
            meta = f.metadata()
            cfg_dict = json.loads(meta["cfg"])
            cfg = OmegaConf.create(cfg_dict)
            model_state = {k: f.get_tensor(k) for k in f.keys()}

        cfg.env.device = self.device
        self.model = TabDPTModel.load(model_state=model_state, config=cfg, use_flash=self.use_flash, clip_sigma=clip_sigma)
        self.model.eval()

        self.max_features = self.model.num_features
        self.max_num_classes = self.model.n_out
        self.compile = compile and self.device == "cuda"
        self.feature_reduction = feature_reduction
        self.faiss_metric = faiss_metric
        assert self.mode in ["cls", "reg"], "mode must be 'cls' or 'reg'"
        assert self.feature_reduction in ["pca", "subsample"], \
                "feature_reduction must be 'pca' or 'subsample'"
        assert self.faiss_metric in ["l2", "ip"], 'faiss_metric must be "l2" or "ip"'

        self.normalizer = normalizer
        if normalizer == "standard":
            self.scaler = StandardScaler()
        elif normalizer == "minmax":
            self.scaler = MinMaxScaler(feature_range=(-1,1))
        elif normalizer == "robust":
            self.scaler = RobustScaler()
        elif normalizer == "power":
            self.scaler = PowerTransformer()
        elif normalizer == "quantile-uniform":
            self.scaler = QuantileTransformer(output_distribution="uniform")
        elif normalizer == "quantile-normal":
            self.scaler = QuantileTransformer(output_distribution="normal")
        elif normalizer == "log1p":
            self.scaler = Log1pScaler()
        elif normalizer is None:
            self.scaler = None
        else:
            raise ValueError(
                'normalizer must be one of '
                '["standard", "minmax", "robust", "power", "quantile-uniform", "quantile-normal", "log1p", None]'
            )

        self.X_train_orig = None
        self.y_train_orig = None
        self.metadata_orig = None

    def fit(self, X: np.ndarray, y: np.ndarray, metadata: Optional[List[Dict]] = None):
        assert isinstance(X, np.ndarray), "X must be a numpy array"
        assert isinstance(y, np.ndarray), "y must be a numpy array"
        assert X.shape[0] == y.shape[0], "X and y must have the same number of samples"
        assert X.ndim == 2, "X must be a 2D array"
        assert y.ndim == 1, "y must be a 1D array"


        if self.missing_indicators:
            inds = np.isnan(X)
            self.has_missing_indicator = inds.any(axis=0)
            inds = inds[:, self.has_missing_indicator].astype(float)
            X = np.hstack((X, inds))

        self.imputer = SimpleImputer(strategy="mean")
        X = self.imputer.fit_transform(X)
        
        if self.scaler:
            X = self.scaler.fit_transform(X)
            
        if self.normalizer == 'quantile-uniform':
            X = 2*X - 1

        self.faiss_knn = FAISS(X, metric=self.faiss_metric, metadata=metadata,
                               index_factory_str=getattr(self, 'faiss_index_factory', None))
        self.n_instances, self.n_features = X.shape
        
        self.X_train = X
        self.y_train = y
        self.metadata = metadata if metadata is not None else [{} for _ in range(len(X))]
        
        # Save original state for reset
        self.X_train_orig = self.X_train.copy()
        self.y_train_orig = self.y_train.copy()
        self.metadata_orig = list(self.metadata)

        if self.n_features > self.max_features and self.feature_reduction == "pca":
            train_x = convert_to_torch_tensor(self.X_train).to(self.device).float()
            q = min(train_x.shape[0], self.max_features)
            _, _, self.V = torch.pca_lowrank(train_x, q=q)

        self.is_fitted_ = True
        if self.compile:
            self.model = torch.compile(self.model)

    def _prepare_prediction(self, X: np.ndarray, class_perm: Optional[np.ndarray] = None, seed: Optional[int] = None):
        check_is_fitted(self)
        

        if self.missing_indicators:
            inds = np.isnan(X)[:, self.has_missing_indicator].astype(float)
            X = np.hstack((X, inds))
        self.X_test = self.imputer.transform(X)
        if self.scaler:
            self.X_test = self.scaler.transform(self.X_test)
            if self.normalizer == 'quantile-uniform':
                self.X_test = 2*self.X_test - 1

        train_x, train_y, test_x = (
            convert_to_torch_tensor(self.X_train).to(self.device).float(),
            convert_to_torch_tensor(self.y_train).to(self.device).float(),
            convert_to_torch_tensor(self.X_test).to(self.device).float(),
        )

        # Apply PCA/subsampling to reduce the number of features if necessary
        if self.n_features > self.max_features:
            if self.feature_reduction == "pca":
                train_x = train_x @ self.V
                test_x = test_x @ self.V
            elif self.feature_reduction == "subsample":
                feat_perm = generate_random_permutation(train_x.shape[1], seed)
                train_x = train_x[:, feat_perm][:, :self.max_features]
                test_x = test_x[:, feat_perm][:, :self.max_features]

        if class_perm is not None:
            assert self.mode == "cls", "class_perm only makes sense for classification"
            inv_perm = np.argsort(class_perm)
            train_y = train_y.to(torch.long)
            inv_perm = torch.as_tensor(inv_perm, device=train_y.device)
            train_y = inv_perm[train_y].to(torch.float)

        return train_x, train_y, test_x

    def append_data(self, X: np.ndarray, y: np.ndarray, metadata: Optional[List[Dict]] = None):
        """
        Appends new data to the estimator's training set and vector database.
        Use reset_data() to revert to the initial fitted state.
        """
        check_is_fitted(self)
        assert isinstance(X, np.ndarray), "X must be a numpy array"
        assert isinstance(y, np.ndarray), "y must be a numpy array"
        assert X.shape[0] == y.shape[0], "X and y must have the same number of samples"

        # Preprocess X using the fitted pipeline
        if self.missing_indicators:
            inds = np.isnan(X)
            # Use the stored missing indicator columns
            # Note: This assumes missing patterns are consistent or we just use the known cols
            inds = inds[:, self.has_missing_indicator].astype(float)
            X_processed = np.hstack((X, inds))
        else:
            X_processed = X

        X_processed = self.imputer.transform(X_processed)
        
        if self.scaler:
            X_processed = self.scaler.transform(X_processed)
            
        if self.normalizer == 'quantile-uniform':
            X_processed = 2*X_processed - 1

        # Drift Detection
        if hasattr(self, 'scaler') and hasattr(self.scaler, 'mean_') and X_processed.shape[0] > 10:
             # Very simple drift check: compare means
             # Assuming standard scaler for simplicity or generic
             # Just checking raw input stats vs scaler stats if available
             new_mean = X_processed.mean(axis=0)
             if hasattr(self.scaler, 'mean_'):
                 # Check delta (heuristic threshold e.g., > 1.0 std dev shift)
                 # This is a bit simplified, robust drift detection is complex.
                 delta = np.abs(new_mean - self.scaler.mean_)
                 if np.any(delta > 1.0): # 1.0 here assumes standardized, so 1 sigma
                     logger.warning("Distribution drift detected in appended data. "
                                    "Model performance may degrade. Consider refitting.")

        # Update storage
        self.X_train = np.vstack((self.X_train, X_processed))
        self.y_train = np.concatenate((self.y_train, y))
        
        new_metadata = metadata if metadata is not None else [{} for _ in range(len(X))]
        self.metadata.extend(new_metadata)
        
        # Update FAISS
        self.faiss_knn.add(X_processed, new_metadata)
        self.n_instances = self.X_train.shape[0]

    def save_state(self, path: str):
        """
        Saves the estimator state including the FAISS index and metadata.
        Does NOT save the backbone TabDPT model weights (assumed static/downloaded),
        only the fitted data state.
        """
        check_is_fitted(self)
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            # Save FAISS + Metadata
            self.faiss_knn.save(os.path.join(path, "faiss"))
            
            # Save Estimator attributes (X_train, scaler, etc)
            # We pickle everything else EXCEPT the heavy torch model and the FAISS object
            state = self.__dict__.copy()
            del state['faiss_knn']
            del state['model'] 
            # We also might want to remove X_train if it's huge?
            # But restoring state requires it for .X_train access if user needs it.
            # FAISS stores its own copy if we trained it, but for Flat index it might not?
            # Actually FAISS python wrapper often references numpy array.
            # For exact persistence, we pickle the attributes.
            
            with open(os.path.join(path, "estimator.pkl"), "wb") as f:
                pickle.dump(state, f)
                
            logger.info(f"State saved to {path}")
        except Exception as e:
            logger.error(f"Failed to save state: {e}")
            raise

    def load_state(self, path: str):
        """
        Loads the estimator state.
        """
        try:
             # Load attributes
             with open(os.path.join(path, "estimator.pkl"), "rb") as f:
                 state = pickle.load(f)
             
             self.__dict__.update(state)
             
             # Re-init Model (since we didn't save it)
             # This assumes self.path is preserved in state
             with safe_open(self.path, framework="pt", device=self.device) as f:
                meta = f.metadata()
                cfg_dict = json.loads(meta["cfg"])
                cfg = OmegaConf.create(cfg_dict)
                model_state = {k: f.get_tensor(k) for k in f.keys()}

             cfg.env.device = self.device
             # Check required args for load that might be missing if restored from old state?
             # Should be fine if state matches code.
             self.model = TabDPTModel.load(model_state=model_state, config=cfg, 
                                           use_flash=self.use_flash, clip_sigma=4.0) # clip_sigma default
             self.model.eval()
             if self.compile:
                 self.model = torch.compile(self.model)

             # Load FAISS
             self.faiss_knn = FAISS.load(os.path.join(path, "faiss"))
             
        except Exception as e:
             logger.error(f"Failed to load state: {e}")
             raise

    def reset_data(self):
        """
        Resets the estimator's data to the state after the last fit() call.
        """
        check_is_fitted(self)
        if self.X_train_orig is None:
            return

        self.X_train = self.X_train_orig.copy()
        self.y_train = self.y_train_orig.copy()
        self.metadata = list(self.metadata_orig)
        self.faiss_knn.reset()
        self.n_instances = self.X_train.shape[0]

    def get_neighbors(self, X: np.ndarray, k: int, filter: Optional[Dict] = None):
        """
        Retrieves k-nearest neighbors for X, optionally filtered by metadata.
        Returns indices relative to the current (potentially expanded) X_train.
        """
        check_is_fitted(self)
        
        # Preprocess Query X
        if self.missing_indicators:
            inds = np.isnan(X)[:, self.has_missing_indicator].astype(float)
            X_processed = np.hstack((X, inds))
        else:
            X_processed = X
            
        X_processed = self.imputer.transform(X_processed)
        if self.scaler:
            X_processed = self.scaler.transform(X_processed)
            if self.normalizer == 'quantile-uniform':
                X_processed = 2*X_processed - 1

        return self.faiss_knn.get_knn_indices(X_processed, k, filter=filter)