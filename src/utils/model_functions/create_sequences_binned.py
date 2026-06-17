import numpy as np
import math

# def create_sequences_binned(data, input_bins):
#     """
#     Create sequences by binning lagged features according to input_bins,
#     reversing oldest→newest, and pairing each windowed X[t] with y[t].
#     """
#     X_seq, y = [], []

#     # Total windows = old sequence_length
#     seq_len = sum((abs(s - e) // st) + 1 for s, e, st in input_bins)
#     max_lag = max(max(abs(s), abs(e)) for s, e, _ in input_bins)

#     # Precompute windows per bin
#     windows_per_bin = []
#     for s, e, st in input_bins:
#         span  = abs(s - e)
#         count = span + 1 if st == 1 else math.ceil(span / st)
#         windows_per_bin.append(count)

#     print(f"Using seq_len={seq_len}, max_lag={max_lag}")

#     # Loop t from max_lag up to len(data)-1 **inclusive**
#     for t in range(max_lag, len(data)):
#         window_feats = []

#         # Build windows in 0→… order
#         for (start, end, step), nwin in zip(input_bins, windows_per_bin):
#             for j in range(nwin):
#                 win_start = start - j * step
#                 win_end   = max(start - (j + 1) * step + 1, end)
#                 sl0 = t + win_end
#                 sl1 = t + win_start + 1
#                 agg = np.mean(data[sl0:sl1, :-1], axis=0)
#                 window_feats.append(agg)

#         # Reverse so slot 0 is the oldest lag, …, slot seq_len‐1 is lag 0
#         window_feats = window_feats[::-1]

#         X_seq.append(np.stack(window_feats, axis=0))
#         # ← here: use the **same** timestamp’s residual, not the next one
#         y.append(data[t, -1])

#     X = np.array(X_seq, dtype=np.float32)
#     Y = np.array(y,     dtype=np.float32)
#     print(f"Created {len(X)} sequences (should be len(data)-{max_lag})")
#     return X, Y






from joblib import Parallel, delayed

def create_sequences_binned(data, input_bins):
    """
    Create sequences by binning lagged features according to input_bins,
    reversing oldest→newest, and pairing each windowed X[t] with y[t].
    This version uses parallelization to speed up the process.
    """
    X_seq, y = [], []

    # Total windows = old sequence_length
    seq_len = sum((abs(s - e) // st) + 1 for s, e, st in input_bins)
    max_lag = max(max(abs(s), abs(e)) for s, e, _ in input_bins)

    # Precompute windows per bin
    windows_per_bin = []
    for s, e, st in input_bins:
        span  = abs(s - e)
        count = span + 1 if st == 1 else math.ceil(span / st)
        windows_per_bin.append(count)

    print(f"Using seq_len={seq_len}, max_lag={max_lag}")

    def process_time_step(t):
        """ Process a single time step t and build windows. """
        window_feats = []

        # Build windows in 0→… order
        for (start, end, step), nwin in zip(input_bins, windows_per_bin):
            for j in range(nwin):
                win_start = start - j * step
                win_end   = max(start - (j + 1) * step + 1, end)
                sl0 = t + win_end
                sl1 = t + win_start + 1
                agg = np.mean(data[sl0:sl1, :-1], axis=0)
                window_feats.append(agg)

        # Reverse so slot 0 is the oldest lag, …, slot seq_len‐1 is lag 0
        window_feats = window_feats[::-1]

        return np.stack(window_feats, axis=0), data[t, -1]

    # Parallelize over the time steps
    results = Parallel(n_jobs=-1)(delayed(process_time_step)(t) for t in range(max_lag, len(data)))

    # Unpack the results
    for window_feats, residual in results:
        X_seq.append(window_feats)
        y.append(residual)

    X = np.array(X_seq, dtype=np.float32)
    Y = np.array(y, dtype=np.float32)
    print(f"Created {len(X)} sequences (should be len(data)-{max_lag})")
    return X, Y
