import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt


def update_q_table(Q, s, a, r, sprime, alpha, gamma):
    """
    This function should update the Q function for a given pair of action-state
    following the q-learning algorithm, it takes as input the Q function, the pair action-state,
    the reward, the next state sprime, alpha the learning rate and gamma the discount factor.
    Return the same input Q but updated for the pair s and a.
    """
    Q[s, a] = Q[s, a] + alpha * (r + gamma * np.max(Q[sprime, :]) - Q[s, a])
    return Q


def epsilon_greedy(Q, s, epsilone):
    """
    This function implements the epsilon greedy algorithm.
    Takes as unput the Q function for all states, a state s, and epsilon.
    It should return the action to take following the epsilon greedy algorithm.
    """
    if np.random.rand() < epsilone:
        return np.random.randint(Q.shape[1])
    else:
        return np.argmax(Q[s, :])


if __name__ == "__main__":
    env = gym.make("Taxi-v3")

    Q = np.zeros([env.observation_space.n, env.action_space.n])

    alpha = 0.5
    gamma = 0.9
    epsilon = 0.1

    n_epochs = 500
    max_iter_per_epoch = 200
    rewards = []

    for e in range(n_epochs):
        total_reward = 0
        S, _ = env.reset()

        for _ in range(max_iter_per_epoch):
            A = epsilon_greedy(Q, S, epsilon)

            Sprime, R, done, _, _ = env.step(A)
            total_reward += R

            Q = update_q_table(Q, S, A, R, Sprime, alpha, gamma)

            S = Sprime

            if done:
                break

        print(f"Episode {e} : Reward = {total_reward}")
        rewards.append(total_reward)

    print("Average reward = ", np.mean(rewards))
    print("Training finished.\n")

    # Plot des récompenses
    plt.plot(rewards)
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.title("Evolution of reward over episodes")
    plt.show()

    env.close()
