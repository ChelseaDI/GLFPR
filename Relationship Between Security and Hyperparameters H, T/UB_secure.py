import random
import pandas as pd


def generate_sequence(l):

    return list(range(l))


def generate_random_list(l):

    if l == 0:
        return []



    result = []
    for i in range(l):

        available_values = [x for x in range(l) if x != i]

        result.append(random.choice(available_values))

    return result


def generate_prob_list_independent(l):



    if l == 0:
        return []


    return [random.random() for _ in range(l)]


def random_binary(p):

    return 1 if random.random() < p else 0


def swap_elements(lst, idx1, idx2):

    lst[idx1], lst[idx2] = lst[idx2], lst[idx1]

    return lst


def count_secure_accuracy(list1, list2):

    same_count = sum(1 for a, b in zip(list1, list2) if a == b)

    secure_accuracy = same_count / len(list1)
    return secure_accuracy


def attack(n, H, T):
    l = n // H
    secure_accuracy_sum = 0
    for _ in range(5 * H):

        sequence = generate_sequence(l)
        model_sequence = list(sequence)
        server_sequence = list(sequence)
        for _ in range(T):
            prob_list_independent = generate_prob_list_independent(l)
            random_list = generate_random_list(l)
            for index, value in enumerate(random_list):

                response_prob = prob_list_independent[index]
                response_result = random_binary(response_prob)
                if response_result:
                    swap_elements(model_sequence, index, value)

                response_result_server = random_binary(0.5)
                if response_result_server:
                    swap_elements(server_sequence, index, value)
        secure_accuracy = count_secure_accuracy(model_sequence, server_sequence)
        secure_accuracy_sum += secure_accuracy
    avg_accuracy = (1 - secure_accuracy_sum / (5 * H))*100

    return avg_accuracy


def main():

    random.seed(42)

    # n = 10690  # JD
    n = 20443  # UB
    H_group = [1, 30, 100, 200, 500, 1000,  2000, 3000, 4000, 5000,8000,10000]
    T_group = [1, 2,3,4,5]
    result = {}


    for t in T_group:
        mid_result = []
        for h in H_group:
            avg_accuracy = attack(n, h, t)
            mid_result.append(avg_accuracy)
        result[t] = mid_result
        print("------------------------------------------")

    columns = []
    h_percentages = []
    for h in H_group:
        percent = round(h / n * 100, 2)
        h_percentages.append(percent)

        columns.append(f'H={h}（{percent}%）')


    df = pd.DataFrame(
        data=[result[t] for t in T_group],
        index=[f'T={t}' for t in T_group],
        columns=columns
    )


    excel_filename = "UB_attack_results_1.xlsx"
    with pd.ExcelWriter(excel_filename, engine='openpyxl') as writer:
        df.to_excel(writer, sheet_name='accuracy', index=True)


        param_df = pd.DataFrame({
            'H': H_group,
            'H_percent(%)': h_percentages,
            'length': [n // h for h in H_group]
        })
        param_df.to_excel(writer, sheet_name='parameters', index=False)



if __name__ == '__main__':
    main()