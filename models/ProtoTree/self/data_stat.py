import os
import matplotlib.pyplot as plt
import numpy as np
import pdb

def stat_gender(data_path):
    dict_counts = {}
    dict_counts["Female"] = 0
    dict_counts["Male"] = 0
    with open(data_path, "r") as f:
        txt_paths = f.readlines()
        for line in txt_paths:
            # pdb.set_trace()
            gender_current = line.split('/')[-2].split("_")[-3]
            if gender_current == "Female":
                dict_counts["Female"]  += 1
            elif gender_current == "Male":
                    dict_counts["Male"] += 1
    return dict_counts

def plot_bar(data_dict:dict, save_path:str):
    plt.figure()
    plt.bar(data_dict.keys(), data_dict.values())

    for i, value in enumerate(data_dict.values()):
        plt.text(i, value + 0.5, str(value), ha='center', fontsize=12)

    plt.xlabel('Gender', fontsize=12)
    plt.ylabel('Numbers', fontsize=12)
    plt.title('The distribution of the dalta smelt dataset', fontsize=12)

    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.show()
    plt.savefig(save_path)

def plot_group_bar(data_dict:dict, save_path:str):
    time_phase  = ["Session1", "Session2", "Session3"]
    x = np.arange(len(time_phase))  # the label locations
    width = 0.25  # the width of the bars
    multiplier = 0

    fig, ax = plt.subplots(layout='constrained')

    for attribute, measurement in data_dict.items():
        offset = width * multiplier
        rects = ax.bar(x + offset, measurement, width, label=attribute)
        ax.bar_label(rects, padding=3)
        multiplier += 1

    # Add some text for labels, title and custom x-axis tick labels, etc.
    ax.set_ylabel('Number')
    ax.set_title('The distribution of the dalta smelt dataset')
    ax.set_xticks(x + width, time_phase)
    ax.legend(loc='upper left', ncols=3)
    ax.set_ylim(0, 400)
    plt.savefig(save_path)


def main():
    save_path = "results/data_distribution"
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    
    data_paths = ["/workspace/data/Delta_Smelt/data_path/txt_path_phase1/data_phase1.txt",
                  "/workspace/data/Delta_Smelt/data_path/txt_path_phase1/data_phase1.txt",
                  "/workspace/data/Delta_Smelt/data_path/txt_path_phase1/data_phase1.txt"]
    Dict_counts = {}

    for data_path in data_paths:
        dict_counts = stat_gender(data_path)
        for key, value in dict_counts.items():
            if key not in Dict_counts.keys():
                Dict_counts[key] = [value]
            else:
                Dict_counts[key].append(value)

    plot_group_bar(Dict_counts, save_path)


if __name__ == "__main__":
    main()