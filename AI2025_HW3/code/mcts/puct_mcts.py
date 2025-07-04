from .node import MCTSNode, INF
from .config import MCTSConfig
from env.base_env import BaseGame
from env.base_env import DRAW

from model.linear_model_trainer import NumpyLinearModelTrainer
import numpy as np

INFINITESIMAL = 1e-9


class PUCTMCTS:
    def __init__(
        self,
        init_env: BaseGame,
        model: NumpyLinearModelTrainer,
        config: MCTSConfig,
        root: MCTSNode = None,
    ):
        self.model = model
        self.config = config
        self.root = root
        if root is None:
            self.init_tree(init_env)
        self.root.cut_parent()

    def init_tree(self, init_env: BaseGame):
        env = init_env.fork()
        obs = env.observation
        self.root = MCTSNode(action=None, env=env, reward=0)
        # compute and save predicted policy
        child_prior, _ = self.model.predict(
            env.compute_canonical_form_obs(obs, env.current_player)
        )
        self.root.set_prior(child_prior)

    def get_subtree(self, action: int):
        # return a subtree with root as the child of the current root
        # the subtree represents the state after taking action
        if self.root.has_child(action):
            new_root = self.root.get_child(action)
            return PUCTMCTS(new_root.env, self.model, self.config, new_root)
        else:
            return None

    def puct_action_select(self, node: MCTSNode):
        # select the best action based on PUCB when expanding the tree

        # pi, _ = self.model.predict(
        #     node.env.compute_canonical_form_obs(
        #         node.env.observation, node.env.current_player
        #     )
        # )  # get the policy and value from the model

        formula_PUCB = (
            node.child_V_total / (node.child_N_visit + INFINITESIMAL)
            + self.config.C
            * node.child_priors
            * np.sqrt(1 + np.sum(node.child_N_visit) / (1 + node.child_N_visit))
        ) * node.action_mask

        filtered_priors = np.where(formula_PUCB == 0, -INF, formula_PUCB)
        return np.argmax(filtered_priors)

    def backup(self, node: MCTSNode, value):
        # backup the value of the leaf node to the root
        # update N_visit and V_total of each node in the path

        # while node.parent is not None:
        #     node.parent.child_N_visit[node.action] += 1
        #     # node.parent.child_V_total[node.action] += value
        #     if node.env.current_player != self.root.env.current_player:
        #         # if node.env.current_player != node.env.current_player
        #         node.parent.child_V_total[node.action] += value
        #     else:
        #         node.parent.child_V_total[node.action] -= value
        #     # update the visit count and total value of the action
        #     # if the current player is the same as the player of the root
        #     # the value should be added to the total value
        #     # else, the value should be subtracted from the total value
        #     node = node.parent
        while node.parent is not None:
            node.parent.child_N_visit[node.action] += 1
            # update the visit count of the action
            node.parent.child_V_total[node.action] += value
            # update the total value of the action

            value = -value
            # flip the value for the next node
            node = node.parent
        # update the value of the parent node

    def pick_leaf(self):
        # select the leaf node to expand
        # the leaf node is the node that has not been expanded
        # create and return a new node if game is not ended

        # do loop, try to find a node which has not been expanded
        if self.root == None:
            raise ValueError("The root node is None, please initialize the tree first.")

        temp_node = self.root

        while True:
            if temp_node == None:
                raise ValueError("The temp_node is None, please check the code.")
            if temp_node.done:
                return temp_node

            # check all the actions which are not expanded
            unexpanded_actions = []
            for act in np.where(temp_node.action_mask == 1)[0]:
                if not temp_node.has_child(act):
                    unexpanded_actions.append(act)

            if unexpanded_actions:
                # if there are unexpanded actions, select one of them
                act = np.random.choice(unexpanded_actions)
                temp_node.add_child(act)
                return temp_node.get_child(act)

            else:
                child_action = self.puct_action_select(temp_node)
                # select the best action based on UCB
                temp_node = temp_node.get_child(child_action)

    def get_policy(self, node: MCTSNode = None):
        # return the policy of the tree(root) after the search
        # the policy conmes from the visit count of each action

        return node.child_N_visit / np.sum(node.child_N_visit)

    def search(self) -> np.ndarray:
        """
        search the tree for n_search times\\
        return the policy of the tree after the search\\
        @return: the policy of the tree after the search
        """
        # search the tree for n_search times
        # eachtime, pick a leaf node,
        #  use the model to get a value and backup the value.
        # return the policy of the tree after the search

        for _ in range(self.config.n_search):

            leaf = self.pick_leaf()
            value = 0

            if leaf.done:
                value += leaf.reward
                # # if the leaf node is a terminal node, get the value from the env

                # if (
                #     leaf.env.current_player == self.root.env.current_player
                #     and leaf.reward != DRAW
                # ):
                #     value = -leaf.reward
                # else:
                #     value = leaf.reward

                # game ended
                # print("game ended")
                # print(f"current board:\n {leaf.env.to_string()}")
                # print(f"current player: {leaf.env.current_player}")
                # print(f"current reward: {leaf.reward}")

            else:
                # if the leaf node is not a terminal node, get the value from the model
                # NOTE: you should compute the policy and value
                #       using the value&policy model!
                obs = leaf.env.observation
                # get the policy and value from the model
                leaf_policy, value = self.model.predict(
                    leaf.env.compute_canonical_form_obs(obs, leaf.env.current_player)
                )  # get the policy and value from the model
                leaf.set_prior(leaf_policy)
                # set the policy of the leaf node

            # backup the value to the root
            self.backup(leaf, value)

        self.root.set_prior(self.get_policy(self.root))

        return self.get_policy(self.root)
