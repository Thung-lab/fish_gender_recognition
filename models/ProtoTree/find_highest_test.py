# path = "/workspace/log/prototree/prototree20250226_17_53_55/log_epoch_overview.csv"
# path = "/workspace/log/prototree/prototree20250226_19_47_22/log_epoch_overview.csv"
path =  "/workspace/log/prototree/prototree20250226_20_21_18/log_epoch_overview.csv"

with open(path, "r") as file:
    lines = file.readlines()

best_epoch = None
best_test_acc = 0.0

for line in lines[1:]:
    values = line.strip().split(",")
    epoch, test_acc, train_acc, train_loss = int(values[0]), float(values[1]), float(values[2]), float(values[3])
    
    if test_acc > best_test_acc:
        best_test_acc = test_acc

print(f"Epoch:{epoch}")
print(f"Best Test Accuracy: {best_test_acc}")
print(f"Corresponding Train Accuracy: {test_acc}")
print(f"Corresponding Train Loss: {train_loss}")