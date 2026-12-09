def choose_best_action(scores_list):
    return scores_list.index(max(scores_list))

print (choose_best_action([0.5, 3.2, -1.0, 2.9]))
print (choose_best_action([-10, -12, -8, -9]))