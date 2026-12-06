import subprocess
import sys

# os.system("streamlit run app/app.py")  # had path issue with folder name, subprocess works fine
print("starting app...")
subprocess.run([sys.executable, "-m", "streamlit", "run", "app/app.py"])
