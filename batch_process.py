import subprocess
import os
import sys

# Define files to process
files = [
    r"H:\2026\20260113 科创研发\招投标\1投标文件1228最终.pdf",
    r"H:\2026\20260113 科创研发\招投标\2没问题版本投标文件1123最终出件.pdf"
]

output_dir = r"H:\2026\20260113 科创研发\招投标\output"

# Ensure output directory exists
os.makedirs(output_dir, exist_ok=True)

for file_path in files:
    if not os.path.exists(file_path):
        print(f"Error: File not found: {file_path}")
        continue

    print(f"\n{'='*50}")
    print(f"Starting processing for: {os.path.basename(file_path)}")
    print(f"{'='*50}\n")
    
    # Construct command
    cmd = ["uv", "run", "mineru", "-p", file_path, "-o", output_dir]
    
    try:
        # Run command and stream output
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            bufsize=1
        )
        
        # Print output in real-time
        for line in process.stdout:
            print(line, end='')
            
        process.wait()
        
        if process.returncode == 0:
            print(f"\nSUCCESS: Finished processing {os.path.basename(file_path)}")
        else:
            print(f"\nFAILURE: Error processing {os.path.basename(file_path)}. Exit code: {process.returncode}")
            
    except Exception as e:
        print(f"\nEXCEPTION: An error occurred while processing {file_path}: {e}")

print(f"\n{'='*50}")
print("Batch processing completed.")
print(f"{'='*50}")
