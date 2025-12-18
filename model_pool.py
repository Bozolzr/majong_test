import atexit
import os
import time
import torch
import _pickle as cPickle
from multiprocessing import Manager
from multiprocessing.shared_memory import SharedMemory, ShareableList
from torch import nn


class ModelPoolServer:
    def __init__(self, capacity, name):
        """
        Initializes the ModelPoolServer with a given capacity and shared memory name.
        """
        self.capacity = capacity
        self.n = 0
        self.model_list = [None] * capacity
        self.shared_model_list = ShareableList([' ' * 1024] * capacity + [self.n], name=name)

        # Register cleanup function to release shared memory
        atexit.register(self.cleanup)

    def cleanup(self):
        """
        Cleanup shared memory on exit, ensuring no resources are left behind.
        """
        for model in self.model_list:
            if model and 'memory' in model:
                try:
                    model['memory'].close()  # Close the shared memory
                    model['memory'].unlink()  # Unlink the shared memory
                except Exception as e:
                    print(f"Error during shared memory cleanup: {e}")

    def push(self, state_dict, metadata={}):
        """
        Pushes a model's state_dict into the shared memory pool, replacing the oldest model if necessary.
        """
        # Determine the index for the new model (FIFO replacement)
        n = self.n % self.capacity

        # Release old model's shared memory
        if self.model_list[n]:
            self.model_list[n]['memory'].close()
            self.model_list[n]['memory'].unlink()

        # Serialize the model state_dict to bytes
        data = cPickle.dumps(state_dict)
        memory = SharedMemory(create=True, size=len(data))
        memory.buf[:] = data[:]

        # Update model metadata
        metadata = metadata.copy()
        metadata['_addr'] = memory.name
        metadata['id'] = self.n
        self.model_list[n] = metadata
        self.shared_model_list[n] = cPickle.dumps(metadata)
        self.n += 1
        self.shared_model_list[-1] = self.n
        metadata['memory'] = memory


class ModelPoolClient:
    def __init__(self, name):
        """
        Initializes the ModelPoolClient and waits for the shared model list to become available.
        """
        while True:
            try:
                self.shared_model_list = ShareableList(name=name)
                n = self.shared_model_list[-1]  # Get the latest model index
                break
            except:
                time.sleep(0.1)

        self.capacity = len(self.shared_model_list) - 1
        self.model_list = [None] * self.capacity
        self.n = 0
        self._update_model_list()

    def _update_model_list(self):
        """
        Updates the local model list based on the shared model list.
        """
        n = self.shared_model_list[-1]
        if n > self.n:
            # If new models are available, update the local list
            for i in range(max(self.n, n - self.capacity), n):
                self.model_list[i % self.capacity] = cPickle.loads(self.shared_model_list[i % self.capacity])
            self.n = n

    def get_model_list(self):
        """
        Retrieves the current list of models from the pool.
        """
        self._update_model_list()
        model_list = []
        if self.n >= self.capacity:
            model_list.extend(self.model_list[self.n % self.capacity:])
        model_list.extend(self.model_list[:self.n % self.capacity])
        return model_list

    def get_latest_model(self):
        """
        Retrieves the latest model from the model pool.
        """
        self._update_model_list()
        while self.n == 0:
            time.sleep(0.1)
            self._update_model_list()
        return self.model_list[(self.n + self.capacity - 1) % self.capacity]

    def load_model(self, metadata):
        """
        Loads a specific model from shared memory based on its metadata.
        """
        self._update_model_list()
        n = metadata['id']
        if n < self.n - self.capacity: 
            return None
        memory = SharedMemory(name=metadata['_addr'])
        state_dict = cPickle.loads(memory.buf)
        return state_dict