# Compare two text files and save common lines to a new file

def find_common_lines(file1, file2, output_file):
    # Read lines from both files
    with open(file1, 'r') as f1, open(file2, 'r') as f2:
        lines1 = set(f1.readlines())
        lines2 = set(f2.readlines())
    
    # Find common lines
    common_lines = lines1.intersection(lines2)
    
    # Write common lines to output file
    with open(output_file, 'w') as out:
        out.writelines(common_lines)

# Usage
# find_common_lines("data/txt_path_phase3_bak/test_data.txt", "data/txt_path_phase3_bak/train_val_data.txt", 'data/txt_path_phase3_bak/compared.txt')
# find_common_lines("data/txt_path_phase3/test_data.txt", "data/txt_path_phase3/train_val_data.txt", 'data/txt_path_phase3/compared.txt')
# find_common_lines("data/txt_path_phase1/test_data.txt", "data/txt_path_phase1/train_val_data.txt", 'data/txt_path_phase1/compared.txt')
find_common_lines("data/txt_path_phase2/test_data.txt", "data/txt_path_phase2/train_val_data.txt", 'data/txt_path_phase2/compared.txt')
find_common_lines("data/txt_path_phase1/test_data.txt", "data/txt_path_phase1/data_phase1.txt", 'data/txt_path_phase1/compared.txt')