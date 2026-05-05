# retrieval.py

import numpy as np
from scipy.spatial.distance import cdist

class ImageRetrievalSystem:
    def __init__(self, feature_type='lbp', metric='euclidean'):
        """
        feature_type: ['lbp', 'nn', 'dnn', 'cnn', 'proposed', 'hybrid', 'color']
        metric: ['euclidean', 'cosine']
        """
        self.feature_type = feature_type
        self.metric = metric
        self.features = []
        self.labels = []
        self.images = []

    def build_database(self, dataset, feature_extractor):
        """
        dataset: PyTorch dataset (Subset or full)
        feature_extractor: object with .extract(image)
        """

        self.features = []
        self.labels = []
        self.images = []

        for i in range(len(dataset)):
            image, label = dataset[i]

            feat = feature_extractor.extract(image)

            self.features.append(feat)
            self.labels.append(label)
            self.images.append(image)

        self.features = np.array(self.features)

    def retrieve(self, query_image, feature_extractor, top_k=5):
        """
        query_image: single image
        returns: indices, distances
        """

        query_feat = feature_extractor.extract(query_image)

        distances = cdist(
            [query_feat],
            self.features,
            metric=self.metric
        )[0]

        indices = np.argsort(distances)[:top_k]

        return indices, distances[indices]

    def retrieve_by_index(self, index, feature_extractor, top_k=5):
        """
        Use an image from dataset as query
        """

        query_image = self.images[index]
        return self.retrieve(query_image, feature_extractor, top_k)

    def get_results(self, indices):
        """
        Returns images and labels for visualization
        """
        results = []
        for idx in indices:
            results.append({
                "image": self.images[idx],
                "label": self.labels[idx]
            })
        return results