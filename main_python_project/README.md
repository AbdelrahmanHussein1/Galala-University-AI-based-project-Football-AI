# AI Football Arena training walkthrough

Open `AI_Football_Arena_Walkthrough.ipynb` for the AIE314 presentation. The notebook includes saved model summaries, learning curves and match comparisons.

- **Sections 1–2** show what Unity observes and rewards, how the actor and critic are built, and how the project collects rollouts and updates PPO.
- **Section 3** runs a small continuous-control exercise using the project's real PPO code. The plot shows held-out action error and training reward.
- **Sections 4–5** explain how we trained the walker and kicker, how to rerun a Unity fine-tune, and how the trained ONNX actors are assigned to the match.
- **Section 6** connects the optional tactical DQN demo to the Bellman equation and course work.

## Run the notebook

From the repository root with a Python 3.10 environment at `.venv`:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.venv\Scripts\python.exe -m pip install -r main_python_project/requirements.txt
.venv\Scripts\python.exe -m jupyter notebook main_python_project/AI_Football_Arena_Walkthrough.ipynb
```

In VS Code, select the project's `.venv` notebook kernel. Start at the first cell when regenerating the outputs. Running the notebook uses local code and data, with temporary directories for the DQN run and demo model export. The Unity fine-tune commands are shown as reference and run separately in PowerShell.
