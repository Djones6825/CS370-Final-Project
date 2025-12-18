# This class stores the episodes, all the states that come in between the initial state and the terminal state. 
# This is later used by the agent for learning by experience, called "exploration". 

import numpy as np
import tensorflow as tf

class GameExperience(object):
    
    # model = neural network model
    # max_memory = number of episodes to keep in memory. The oldest episode is deleted to make room for a new episode.
    # discount = discount factor; determines the importance of future rewards vs. immediate rewards
    
    def __init__(self, model, target_model, max_memory=100, discount=0.95):
        self.model = model
        self.target_model = target_model
        self.max_memory = max_memory
        self.discount = discount
        self.memory = list()
        self.num_actions = model.output_shape[-1]
    
    # Stores episodes in memory
    
    def remember(self, episode):
        # episode = [envstate, action, reward, envstate_next, game_over]
        # memory[i] = episode
        # envstate == flattened 1d maze cells info, including pirate cell (see method: observe in TreasureMaze.py)
        self.memory.append(episode)
        if len(self.memory) > self.max_memory:
            del self.memory[0]

    # Predicts the next action based on the current environment state        
    def predict(self, envstate):
        envstate = np.asarray(envstate, dtype=np.float32)
        if envstate.ndim == 1:
            envstate = np.expand_dims(envstate, axis=0)
        return self.model.predict(envstate)[0]

    def get_data(self, data_size=10):
        # envstate = flattened 1d environment observation
        # num_actions = 4 -> [UP, DOWN, LEFT, RIGHT]
        #     targets = numpy array, targets[i] = optimal action at step i
        # returns inputs = [envstate1, envstate2, ... envstateN]
        # and targets = [opt_action1, opt_action2, ... opt_actionN]
        
        mem_size = len(self.memory)
        
        env_size = self.memory[0][0].shape[1]
        inputs = np.zeros((min(mem_size, data_size), env_size))
        targets = np.zeros((min(mem_size, data_size), self.num_actions))
        
        # Sample a random batch from memory
        idx = np.random.choice(range(mem_size), size=min(mem_size, data_size), replace=False)
        
        for i, j in enumerate(idx):
            state, action, reward, next_state, done = self.memory[j]
            
            # Predict Q-values for the current state
            targets[i] = self.model.predict(state)[0]
            
            # Q-value update for terminal/non-terminal states
            if done:
                targets[i, action] = reward
            else:
                # Predict Q-values for the next state using the target network
                Q_next = self.target_model.predict(next_state)[0]
                targets[i, action] = reward + self.discount * np.max(Q_next)
            
            inputs[i] = state
        
        return inputs, targets