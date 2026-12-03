# Jarvis

A free voice assistant that runs on this laptop. It only needs the internet when you ask it to look something up online or open a website.

## Using it

Jarvis starts when you log in and greets you when you return to the laptop. Say **"Hey Jarvis"**, wait for the chime if you like, then speak. You can keep talking without repeating the wake word until you pause for about 6 seconds. Say "Hey Jarvis" while it's talking to interrupt it.

Try:

- "What's my battery at?"
- "Open Chrome" or "Close Chrome"
- "Set the volume to 40" or "Turn it down"
- "Set the brightness to 60"
- "Pause the music" or "Next track"
- "Open the MinGW folder" or "Open my downloads"
- "Open the file called resume"
- "My name is ..." or "Remember that I prefer dark roast"
- "What do you remember about me?" or "What did we talk about yesterday?"
- "Remind me at 9 to call Rahul" or "Set a timer for 5 minutes"
- "What reminders do I have?" or "Cancel the reminder about Rahul"
- "Search the web for what MinGW is"
- "What's this error on my screen?" or "Read my screen"
- "Lock the screen" or "Shut down the laptop"

Closing apps, forgetting something, and shutting down, restarting or sleeping the laptop need a spoken "yes" first.

## Good to know

- **If Jarvis stops:** a small watchdog restarts it within seconds, so you may hear the greeting again. Use the stop script below to turn it off properly.
- **Finding files:** Jarvis searches your home folder and drives for up to 10 seconds, nearest folders first. Naming the drive or folder helps with things buried deep. It skips Windows, AppData and program clutter such as `node_modules`.
- **Programs and scripts:** Jarvis shows these in their folder instead of running them. Use "Open ..." with an installed app's name to start it.
- **Reminders:** these wait while the screen is locked or the laptop is asleep, then play when you return. They survive restarts, but Jarvis can only say them out loud, so you won't hear one if the laptop is muted.
- **Screen reading:** Jarvis reads text in the active window, and only when you ask. It can't describe pictures.
- **Safety:** after reading the screen, a web result or a past conversation, Jarvis can only answer for the rest of that request. It can't take actions, so text on a web page can't tell it to do something.
- **Web search:** your search goes to DuckDuckGo, through a free unofficial library that could stop working if the site changes.

## Your data

Memory, past conversations and reminders are in `data\jarvis.db`. What Jarvis heard and said is also in `logs\`. Neither leaves this laptop. To wipe everything, stop Jarvis and delete both folders.

## Controls

Run these in PowerShell from `D:\Jarvis`:

| Action | Command |
|---|---|
| Start now | `.\scripts\start_jarvis.ps1` |
| Stop | `.\scripts\stop_jarvis.ps1` |
| Start at login | `.\scripts\install_startup.ps1` |
| Don't start at login | `.\scripts\uninstall_startup.ps1` |
| See what it heard and did | `Get-Content logs\jarvis.log -Tail 30` |
| See if it ever stopped | `Get-Content logs\watchdog.log -Tail 10` |
| Run the tests | `.\.venv\Scripts\python.exe -m pytest tests` |

## Settings

Edit `jarvis/config.py` and restart Jarvis to change:

- `TITLE`: what it calls you
- `OLLAMA_MODEL`: the AI model
- `WAKE_CANDIDATE_SCORE`: lower it if "Hey Jarvis" gets missed. Scores below `WAKE_THRESHOLD` are only accepted if speech recognition also hears "Jarvis"
- `WAKE_THRESHOLD`: raise it if Jarvis wakes by accident
- `MIN_SPEECH_RMS`: lower it if Jarvis cuts you off or doesn't hear you
- `FILE_SEARCH_SECONDS`: how long to look for a folder or file

## How it fits together

| File | Job |
|---|---|
| `jarvis/assistant.py` | Main loop |
| `jarvis/hearing.py` | Microphone, wake word (openWakeWord), speech recognition (faster-whisper) |
| `jarvis/voice.py` | Speech (Piper) |
| `jarvis/brain.py` | AI conversation (Ollama), confirmations, safety rules |
| `jarvis/tools.py` | Everything Jarvis can do. Add new abilities to `TOOLS` |
| `jarvis/files.py` | Finds folders and files by spoken name |
| `jarvis/memory.py` | Saved facts, past conversations and reminders |
| `jarvis/reminders.py` | Works out reminder times and announces them |
| `jarvis/web.py` | Web search (DuckDuckGo) |
| `jarvis/screen.py` | Screen reading (built-in Windows text recognition) |
| `jarvis/session.py` | Detects unlocking and waking from sleep |
| `jarvis/watchdog.py` | Restarts Jarvis if it stops. This is what runs at login |

To reinstall on a new setup: create `.venv`, run `pip install -r requirements.txt`, then run `python scripts/download_models.py`.
