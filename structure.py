import os

# List of files to create
files = [
    "config.py",
    "data_handler.py",
    "main.py",
    "model_builder.py",
    "predictor.py",
    "requirements.txt",
    "utils.py",
    "visualizer.py"
]

# Create files if they don’t exist
for file_name in files:
    with open(file_name, 'w') as f:
        # Add a simple header comment inside each Python file
        if file_name.endswith(".py"):
            f.write(f"# {file_name}\n# Created automatically\n")
        elif file_name == "requirements.txt":
            f.write("# Add your project dependencies here\n")

print("Project structure created successfully!")
