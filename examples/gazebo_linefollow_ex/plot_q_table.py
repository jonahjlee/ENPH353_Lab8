import matplotlib.pyplot as plt
import pickle
import qlearn
import numpy as np

if __name__ == "__main__":
    ql = qlearn.QLearn(1, 1, 1, 1) # garbage values
    ql.loadQ("QValues")
    q_vals = ql.q

    action_set = set()
    state_set = set()

    for key, val in q_vals.items():
        state, action = key
        
        action_set.add(action)
        state_set.add(state)

    state_set.remove("0,0,0")  # end of run, line lost (no decision to make)

    actions = sorted(list([ae.name for ae in action_set]))
    states = sorted(list(state_set))

    q_table = np.zeros((len(states), len(actions)))

    for key, val in q_vals.items():
        state, action_enum = key
        action = action_enum.name
        try:
            i_a = actions.index(action)
            i_s = states.index(state)
            q_table[i_s, i_a] = val
        except ValueError:
            # Not in plot; ignore
            pass

    print(q_table)
    plt.imshow(q_table)
    plt.yticks(range(len(states)), states)
    plt.xticks(range(len(actions)), actions, rotation=30)
    plt.colorbar()
    plt.title("Q-Table")
    plt.xlabel("Action")
    plt.ylabel("State")
    plt.show()


    fig, axes = plt.subplots(len(states), 1, figsize=(6, 2 * len(states)))
    plt.tight_layout()

    for i, ax in enumerate(axes):
        row = q_table[i].reshape(1, -1)

        im = ax.imshow(row, aspect='auto')

        ax.set_yticks([0])
        ax.set_yticklabels([states[i]])

        ax.set_xticks(range(len(actions)))
        ax.set_xticklabels(actions, rotation=30)

        ax.set_ylabel("State")
        ax.set_xlabel("Action")

        fig.colorbar(im, ax=ax)

    plt.tight_layout()
    plt.show()