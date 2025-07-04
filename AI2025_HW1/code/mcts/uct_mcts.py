from .node import MCTSNode, INF
from .config import MCTSConfig
from env.base_env import BaseGame
from env.base_env import EPS, DRAW, BLACK, WHITE

import numpy as np

INF = 1e9  # a large value to represent infinity
INFINITESIMAL = 1e-9  # a small value to avoid division by zero
# PRIOR_INIT_VALUE = 300.0  # initial value for prior
EXTRA_REWARD = INF  # extra reward for the winner


class UCTMCTSConfig(MCTSConfig):  # 继承自MCTSConfig类
    def __init__(self, n_rollout: int = 1, *args, **kwargs):
        MCTSConfig.__init__(self, *args, **kwargs)
        self.n_rollout = n_rollout


class UCTMCTS:
    def __init__(
        self, init_env: BaseGame, config: UCTMCTSConfig, root: MCTSNode = None
    ):
        self.config = config
        self.root = root
        if root is None:
            self.init_tree(init_env)
        self.root.cut_parent()

    def init_tree(self, init_env: BaseGame):
        # initialize the tree with the current state
        # fork the environment to avoid side effects
        env = init_env.fork()
        self.root = MCTSNode(
            action=None,
            env=env,
            reward=0,
        )

    def get_subtree(self, action: int):
        # return a subtree with root as the child of the current root
        # the subtree represents the state after taking action
        if self.root.has_child(action):
            new_root = self.root.get_child(action)
            return UCTMCTS(new_root.env, self.config, new_root)
        else:
            return None

    def uct_action_select(self, node: MCTSNode) -> int:
        # select the best action based on UCB when expanding the tree
        log_parent_sum = np.log2(
            np.sum(node.child_N_visit) + 2
        )  # log N(s), plus 1 to ensure that log value is not 0

        node.child_priors = (
            node.child_V_total / (node.child_N_visit + INFINITESIMAL)
            + self.config.C
            * np.sqrt(log_parent_sum / (node.child_N_visit + INFINITESIMAL))
        ) * node.action_mask

        filtered_priors = np.where(node.child_priors == 0, -INF, node.child_priors)
        return np.argmax(filtered_priors)

    def backup(self, node: MCTSNode, value: float) -> None:
        # backup the value of the leaf node to the root
        # update N_visit and V_total of each node in the path

        while node.parent is not None:
            node.parent.child_N_visit[node.action] += 1
            # node.parent.child_V_total[node.action] += value
            if node.env.current_player != self.root.env.current_player:
                # if node.env.current_player != node.env.current_player
                node.parent.child_V_total[node.action] += value
            else:
                node.parent.child_V_total[node.action] -= value
            # update the visit count and total value of the action
            # if the current player is the same as the player of the root
            # the value should be added to the total value
            # else, the value should be subtracted from the total value
            node = node.parent

        # correct
        # current_player = node.env.current_player
        # while node.parent is not None:
        #     node.parent.child_N_visit[node.action] += 1
        #     if node.env.current_player != current_player:
        #         node.parent.child_V_total[node.action] += value
        #     else:
        #         node.parent.child_V_total[node.action] -= value
        #     # update the visit count and total value of the action
        #     # if the current player is the same as the player of the initial node player
        #     # the value should be added to the total value
        #     # else, the value should be subtracted from the total value
        #     node = node.parent

    def rollout(self, node: MCTSNode) -> float:
        # simulate the game until the end
        # return the reward of the game
        # NOTE: the reward should be convert to the perspective of the current player!

        # if the game is ended, return the reward
        # else, rollout the game for n_rollout times

        rollout_value_sum = 0
        for _ in range(self.config.n_rollout):
            if node.reward == 0:  # reward is 0
                # if the game is not ended, rollout the game for n_rollout times
                temp_env = node.env.fork()
                temp_current_player = temp_env.current_player
                temp_reward = 0
                while True:
                    indices = np.where(temp_env.action_mask == 1)[0]
                    action = np.random.choice(indices)
                    _, temp_reward, _ = temp_env.step(action)
                    if temp_reward != 0:
                        # if the game is ended, return the reward
                        if (
                            temp_current_player == temp_env.current_player
                            # if current player is the same as the player of the node
                            # temp_env.current_player means which player should play at this state
                            and temp_reward != DRAW
                        ):
                            temp_reward *= -1
                            # convert the reward to the perspective of the current player
                        break
                # add temp_reward to the rollout_value_sum
                rollout_value_sum += temp_reward

        return rollout_value_sum / self.config.n_rollout
        # return the average reward of the n_rollout games

    def pick_leaf(self) -> MCTSNode:
        # select the leaf node to expand
        # the leaf node is the node that has not been expanded
        # create and return a new node if game is not ended

        # do loop, try to find a node which has not been expanded
        temp_node = self.root
        while True:
            if temp_node.done:
                return temp_node
            child_action = self.uct_action_select(temp_node)
            # select the best action based on UCB
            if temp_node.children.get(child_action) is None:
                # if the action is not in the children, add the child and return the new node
                # if temp_node.env.action_mask[temp_node.action] == 0:
                #     temp_node.action = self.uct_action_select(temp_node)

                return temp_node.add_child(child_action)
                # return temp_node.add_child(np.random
            else:
                temp_node = temp_node.get_child(child_action)

    def get_policy(self, node: MCTSNode = None) -> np.ndarray:
        # return the policy of the tree(root) after the search
        # the policy comes from the visit count of each action

        return node.child_N_visit / np.sum(node.child_N_visit)

        ########################
        # TODO: your code here #
        ########################
        # return np.ones(len(node.child_N_visit)) / len(node.child_N_visit)
        ########################

    def search(self):
        # search the tree for n_search times
        # eachtime, pick a leaf node, rollout the game (if game is not ended)
        #   for n_rollout times, and backup the value.
        # return the policy of the tree after the search

        for _ in range(self.config.n_search):
            leaf = self.pick_leaf()
            value = 0
            # if leaf.done:

            if not leaf.reward:  # if the game is not ended (reward is 0)
                ## if the game is not ended, the value is the reward of the rollout
                value = self.rollout(leaf)  # rollout the game for n_rollout times

            else:  # if the game is ended, the value is the reward
                if (
                    leaf.env.current_player == self.root.env.current_player
                    and leaf.reward != DRAW
                ):
                    # if the game is ended, return the reward
                    # convert the reward to the perspective of the current player
                    value = -leaf.reward  # * EXTRA_REWARD
                else:
                    value = leaf.reward  # * EXTRA_REWARD
                # find the reward of the leaf node
                # end, then the value is the reward
                # then backup the value to the root

            self.backup(leaf, value)

        return self.get_policy(self.root)
