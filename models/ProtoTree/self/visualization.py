import os
from matplotlib import pyplot as plt
import pdb



def plot_logs_fig(input_path, save_path):
    metrics = dict("")

    with open(input_path, 'r') as f:
        contents = f.readlines()
        contents_keys = contents[0]
        contents_ele = contents[1:]
        for line in contents_ele:
            # pdb.set_trace()
            keys = [ele for ele in contents_keys.strip().split(",")]
            elements = [ele for ele in line.strip().split(",")]

            for key, value in zip(keys, elements):
                # pdb.set_trace()
                value = int(value) if value.isdigit() else float(value)
                if key in metrics:
                    metrics[key].append(value)
                else:
                    metrics[key] = [value]



    # plot one figure

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # train_loss
    axes[0].plot(metrics['epoch'], metrics['mean_train_crossentropy_loss_during_epoch'], label="train_loss", marker='o', color='blue')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title("Train Loss")
    axes[0].legend()

    # train_acc
    axes[1].plot(metrics['epoch'], metrics['mean_train_acc'], label="train_acc", marker='s', color='green')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].set_title("Train Accuracy")
    axes[1].legend()

    # test_acc
    axes[2].plot(metrics['epoch'], metrics['test_acc'], label="test_acc", marker='^', color='red')
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('Accuracy')
    axes[2].set_title("Test Accuracy")
    axes[2].legend()

    plt.tight_layout()
    plt.show()
    fig.savefig(os.path.join(save_path, "metrics_subplots.png"))






def main():
    # txt_path = ["/workspace/runs/prototree_delta_smelt3_11_26/log_epoch_overview.csv",
    #             ]
    txt_path = ["/workspace/runs/prototree_delta_smelt3_12_2_6/log_epoch_overview.csv",
                ]
    
    input_path = txt_path[0]
    save_path = input_path.replace("runs", "results").replace(".csv","")
    # pdb.set_trace()
    if not os.path.exists(save_path):
        os.makedirs(save_path)
        
    plot_logs_fig(input_path, save_path)

if __name__ == "__main__":
    main()