import numpy as np
X=np.load("repro_sub-01_X.npy",mmap_mode="r"); np.save("repro_sub-01_X125.npy", np.ascontiguousarray(X[:,:,::4])); print("X125", X[:,:,::4].shape)