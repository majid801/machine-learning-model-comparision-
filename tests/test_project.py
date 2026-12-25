import unittest
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from src.pipeline import models
class TestProject(unittest.TestCase):
    def test_dataset_dimensions(self):
        d=load_breast_cancer()
        self.assertEqual(d.data.shape,(569,30))
        self.assertEqual(len(d.target),569)
    def test_five_models_available(self):
        m=models()
        self.assertEqual(len(m),5)
        self.assertIn("Random Forest",m)
    def test_stratified_split_has_both_classes(self):
        d=load_breast_cancer()
        a,b,ya,yb=train_test_split(d.data,d.target,test_size=.2,stratify=d.target,random_state=42)
        self.assertEqual(set(np.unique(ya)),{0,1})
        self.assertEqual(set(np.unique(yb)),{0,1})
if __name__=="__main__": unittest.main()
