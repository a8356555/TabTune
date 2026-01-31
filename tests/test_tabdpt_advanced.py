
import pytest
import numpy as np
import torch
from unittest.mock import MagicMock, patch
import json
import os
import logging

from tabtune.models.tabdpt.estimator import TabDPTEstimator
from tabtune.models.tabdpt.utils import FAISS

# Mock Config for TabDPT
class MockConfig:
    def __init__(self):
        self.model = MagicMock()
        self.model.max_num_features = 10
        self.model.n_out = 2
        self.model.nhead = 2
        self.model.emsize = 16
        self.model.nhid_factor = 2
        self.model.nlayers = 2
        
        self.training = MagicMock()
        self.training.dropout = 0.1
        
        self.env = MagicMock()
        self.env.device = "cpu"

class TestFAISS:
    """Tests for the bespoke FAISS wrapper in utils.py"""
    
    def test_faiss_metadata_and_filter(self):
        # Setup data
        X = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]], dtype=np.float32)
        metadata = [{'group': 'A'}, {'group': 'A'}, {'group': 'B'}]
        
        # Init FAISS
        knn = FAISS(X, metric='l2', metadata=metadata)
        
        # Test 1: Standard search
        query = np.array([[1.0, 0.0]], dtype=np.float32)
        indices = knn.get_knn_indices(query, k=1)
        assert indices[0][0] == 0 # Should match itself
        
        # Test 2: filtered search (Group B)
        # Point 0 is closest, but it's Group A. Point 2 is Group B.
        indices_b = knn.get_knn_indices(query, k=1, filter={'group': 'B'})
        assert indices_b[0][0] == 2
        
        # Test 3: Filtered search (Group A)
        indices_a = knn.get_knn_indices(query, k=1, filter={'group': 'A'})
        assert indices_a[0][0] == 0
        
    def test_faiss_append(self):
        X = np.array([[1.0]], dtype=np.float32)
        knn = FAISS(X, metric='l2', metadata=[{'id': 1}])
        
        # Append new data
        X_new = np.array([[2.0]], dtype=np.float32)
        knn.add(X_new, metadata=[{'id': 2}])
        
        # Search for new data
        query = np.array([[2.0]], dtype=np.float32)
        indices = knn.get_knn_indices(query, k=1)
        assert indices[0][0] == 1 # The newly appended item (index 1)
        
        # Filter search for new data
        indices_filter = knn.get_knn_indices(query, k=1, filter={'id': 2})
        assert indices_filter[0][0] == 1

    def test_faiss_reset(self):
        X = np.array([[1.0]], dtype=np.float32)
        knn = FAISS(X, metadata=[{'v': 1}])
        
        knn.add(np.array([[2.0]], dtype=np.float32), metadata=[{'v': 2}])
        assert len(knn.metadata) == 2
        
        knn.reset()
        assert len(knn.metadata) == 1
        assert knn.metadata[0]['v'] == 1
        
        # Verify index is also reset (search for 2.0 should find 1.0 at index 0 now)
        query = np.array([[2.0]], dtype=np.float32)
        indices = knn.get_knn_indices(query, k=1)
        assert indices[0][0] == 0

@patch('tabtune.models.tabdpt.estimator.hf_hub_download')
@patch('tabtune.models.tabdpt.estimator.safe_open')
@patch('tabtune.models.tabdpt.estimator.TabDPTModel')
class TestTabDPTEstimatorAdvanced:
    
    def setup_method(self, method):
        # Common setup args
        self.args = {
            'mode': 'cls',
            'inf_batch_size': 32,
            'model_weight_path': '/fake/path'
        }

    def _mock_estimator_init(self, mock_model_cls, mock_safe_open, mock_hf_download):
        """Helper to init estimator with mocked internals"""
        # Mock file context
        mock_file = MagicMock()
        mock_file.metadata.return_value = {"cfg": json.dumps({"env": {"num_features": 10, "num_classes": 2, "feature_type": "continuous"}})}
        mock_file.keys.return_value = ["weight1"]
        mock_file.get_tensor.return_value = torch.tensor([1.0])
        # Need to support enter/exit
        mock_file.__enter__.return_value = mock_file
        mock_file.__exit__.return_value = None
        
        mock_safe_open.return_value = mock_file
        
        # Mock TabDPTModel.load
        mock_model_instance = MagicMock()
        mock_model_instance.num_features = 10
        mock_model_instance.n_out = 2
        mock_model_cls.load.return_value = mock_model_instance
        
        clf = TabDPTEstimator(**self.args)
        return clf

    def test_fit_with_metadata_complex_filter(self, mock_model_cls, mock_safe_open, mock_hf_download):
        clf = self._mock_estimator_init(mock_model_cls, mock_safe_open, mock_hf_download)
        
        X = np.array([[1.0, 0.0], [0.95, 0.0], [0.5, 0.5], [0.0, 1.0]]) 
        X_padded = np.pad(X, ((0,0),(0,8))) # Pad to 10
        y = np.zeros(4)
        
        # Metadata
        meta = [
            {'age': 20, 'group': 'A'},
            {'age': 30, 'group': 'A'},
            {'age': 40, 'group': 'B'},
            {'age': 25, 'group': 'B'}
        ]
        
        clf.fit(X_padded, y, metadata=meta)
        
        q = np.array([[1.0] + [0.0]*9])
        
        # Test 1: Age > 25 (Should include index 1 (30, A) and 2 (40, B))
        # Index 0 is 20 (skip). Index 3 is 25 (not > 25).
        # Query is close to index 0/1. 
        # Expected: index 1 is closest valid.
        indices = clf.get_neighbors(q, k=1, filter={'age': {'>': 25}})
        assert indices[0][0] == 1
        
        # Test 2: Group in [B] AND Age < 30
        # Index 2 is B (40) -> fail age
        # Index 3 is B (25) -> pass age
        indices = clf.get_neighbors(q, k=1, filter={'group': {'in': ['B']}, 'age': {'<': 30}})
        assert indices[0][0] == 3

    def test_persistence(self, mock_model_cls, mock_safe_open, mock_hf_download, tmp_path):
        clf1 = self._mock_estimator_init(mock_model_cls, mock_safe_open, mock_hf_download)
        
        X = np.zeros((10, 10))
        y = np.zeros(10)
        meta = [{'id': i} for i in range(10)]
        clf1.fit(X, y, metadata=meta)
        clf1.append_data(np.zeros((5, 10)), np.zeros(5), metadata=[{'id': 999}]*5)
        
        save_path = tmp_path / "test_model_state"
        # ensure parent dir exists if save_state relies on it, or relies on os being imported in estimator
        # The error might be because save_state uses os.makedirs and we mocked something that broke os? 
        # No, probably simple missing import in test function if used there. 
        # But here only tmp_path (pathlib) is used. 
        # Lets just run it.
        clf1.save_state(str(save_path))
        
        # Load into new instance
        clf2 = self._mock_estimator_init(mock_model_cls, mock_safe_open, mock_hf_download)
        clf2.load_state(str(save_path))
        
        assert clf2.n_instances == 15
        assert len(clf2.metadata) == 15
        assert clf2.metadata[-1]['id'] == 999

    def test_drift_detection(self, mock_model_cls, mock_safe_open, mock_hf_download, caplog):
        clf = self._mock_estimator_init(mock_model_cls, mock_safe_open, mock_hf_download)
        
        # Fit with low variance data check
        X = np.random.normal(0, 0.1, (100, 10))
        y = np.zeros(100)
        clf.fit(X, y)
        
        # Manually force scaler stats to ensure we know the baseline
        if clf.scaler:
             clf.scaler.mean_ = np.zeros(10)
             clf.scaler.scale_ = np.ones(10)
        
        # Append massive shifted data (Drift)
        X_drift = np.random.normal(100, 1, (20, 10)) 
        
        # Ensure we capture from the correct logger
        with caplog.at_level(logging.WARNING, logger="tabtune.models.tabdpt.estimator"):
             clf.append_data(X_drift, np.zeros(20))
             
        assert "Distribution drift detected" in caplog.text

    def test_index_factory(self, mock_model_cls, mock_safe_open, mock_hf_download):
        # Inject factory arg
        self.args['faiss_index_factory'] = "IVF1,Flat" 
        
        clf = self._mock_estimator_init(mock_model_cls, mock_safe_open, mock_hf_download)
        
        X = np.random.rand(50, 10).astype(np.float32)
        y = np.zeros(50)
        
        # Mock faiss.index_factory to return a simple Flat index to avoid training issues/segfaults
        # while verifying that the factory string was passed correctly.
        with patch('tabtune.models.tabdpt.utils.faiss.index_factory') as mock_factory:
            # Return regular flat index so fit proceeds
            mock_factory.return_value = FAISS(X)._create_index() 
            
            clf.fit(X, y)
            
            # Verify our factory was called with the string
            mock_factory.assert_called_with(10, "IVF1,Flat", 0) # 0 is L2 metric constant usually
            
        assert clf.faiss_knn.index_factory_str == "IVF1,Flat"
