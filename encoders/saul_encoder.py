"""Graph-matching adapter for the SAUL encoder from the BreakingBAD artifact.

Records use the same canonical bigram preprocessing as the PluribuS adapter and
the SAUL linkage runner: fields are lowercased, restricted to [a-z0-9],
concatenated without a separator and bigrammed once. The incidence vectors are
passed to SAUL's encoder directly, with its extra unknown-bigram coordinate unset.
"""

from __future__ import annotations

import gc
import os
import pickle

import numpy as np

from pluribus_helpers.config import ALPHABET, CANONICAL_NUM_BITS, CANONICAL_Q
from pluribus_helpers.dataset import DatasetAdapter, DatasetSpec

from .encoder import Encoder, validate_metric

ENCODE_BATCH = 4096


class SAULGMAEncoder(Encoder):
    def __init__(self, *, secret: str, num_hash_func: int, length: int = 1024, workers: int = -1) -> None:
        from BreakingBAD.encoders.saul_encoder import SaulEncoder

        self.workers = (os.cpu_count() or 1) if workers == -1 else max(1, int(workers))
        self.num_bits = int(length)
        self.encoder = SaulEncoder(secret=str(secret), ngram_size=CANONICAL_Q, mh_length=self.num_bits,
                                   num_hash_func=int(num_hash_func), workers=self.workers, charset=ALPHABET)
        if self.encoder.universe_ngram_count != CANONICAL_NUM_BITS:
            raise ValueError("SAUL's bigram universe must match the canonical alphabet")

    def encode(self, data) -> np.ndarray:
        records = list(data)
        if not records:
            return np.zeros((0, self.num_bits), dtype=np.uint8)
        adapter = DatasetAdapter(DatasetSpec(tuple(range(len(records[0])))))
        encodings = np.empty((len(records), self.num_bits), dtype=np.uint8)
        for start in range(0, len(records), ENCODE_BATCH):
            batch = records[start:start + ENCODE_BATCH]
            plain, _ = adapter.adapt(batch).plain_matrix()
            # Same column order as SAUL's product(ALPHABET, repeat=2) universe.
            inputs = np.zeros((len(batch), CANONICAL_NUM_BITS + 1), dtype=bool)
            inputs[:, :-1] = plain
            encodings[start:start + len(batch)] = self.encoder.encode(inputs, pass_oh=True)
        return encodings

    def _pairwise_metric_values(self, encodings: np.ndarray, metric: str, similarity: bool) -> np.ndarray:
        values = encodings.astype(np.int32, copy=False)
        weights = values.sum(axis=1, dtype=np.int32)
        common = values @ values.T
        denominator = weights[:, None] + weights[None, :]
        hamming_distance = denominator - 2 * common
        if metric == "dice":
            output = np.ones_like(common, dtype=np.float32)
            nonzero = denominator > 0
            output[nonzero] = 2.0 * common[nonzero] / denominator[nonzero]
            return output if similarity else 1.0 - output
        if metric == "hamming_distance":
            output = hamming_distance.astype(np.float32, copy=False)
            return 1.0 - output / float(self.num_bits) if similarity else output
        if metric == "hamming_similarity":
            output = 1.0 - hamming_distance.astype(np.float32) / float(self.num_bits)
            return output if similarity else 1.0 - output
        raise ValueError(f"unsupported SAUL graph metric: {metric}")

    def encode_and_compare(self, data, uids, metric, sim=True, store_encs=False):
        validate_metric(metric, ("dice", "hamming_distance", "hamming_similarity"), label="metric")
        count = len(uids)
        if count < 2:
            return np.zeros((0, 3), dtype=np.float32)
        encodings = self.encode(data)
        if store_encs:
            os.makedirs("./graphMatching/data/encodings", exist_ok=True)
            by_uid = {str(uid): encodings[index] for index, uid in enumerate(uids)}
            with open("./graphMatching/data/encodings/encoding_dict.pck", "wb") as handle:
                pickle.dump(by_uid, handle, pickle.HIGHEST_PROTOCOL)
        metric_values = self._pairwise_metric_values(encodings, metric, sim)
        upper = np.triu_indices(count, k=1)
        result = np.empty((upper[0].size, 3), dtype=np.float32)
        result[:, 0] = np.asarray(uids, dtype=np.float64)[upper[0]]
        result[:, 1] = np.asarray(uids, dtype=np.float64)[upper[1]]
        result[:, 2] = metric_values[upper]
        del metric_values, encodings
        gc.collect()
        return result
