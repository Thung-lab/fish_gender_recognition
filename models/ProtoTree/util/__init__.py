# models/ProtoTree/__init__.py

print("Initializing ProtoTree util package...")

# You can also run setup code
import os

project_root = os.path.dirname(__file__)
print(f"Project root: {project_root}")

# Or execute a function immediately
def setup():
    print("Running setup inside __init__.py")

setup()
