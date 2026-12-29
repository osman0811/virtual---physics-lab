# VPLab – Virtual Physics Laboratory

**Explore. Simulate. Discover.**

## Start

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL displayed by Streamlit.

## Experiments

The laboratory includes 27 selectable modules:

1. Free fall
2. Projectile motion
3. Simple pendulum
4. Harmonic oscillator
5. Damped oscillations
6. Forced oscillations
7. Resonance
8. RC circuit
9. RLC circuit
10. Ohm's law
11. Circular motion
12. Radioactivity
13. Exponential growth/decay
14. Thin lenses
15. Mirrors
16. Mechanical waves
17. Fourier series
18. Thermal diffusion
19. Hooke's law
20. Custom experiment
21. Atwood machine
22. Coupled oscillators
23. Wave interference
24. Refraction (Snell's law)
25. Coulomb's law
26. Charged particle in a magnetic field
27. Ideal gas (isothermal process)

## Interface

- Arabic, French, and English interface, including RTL layout for Arabic
- Parameter sidebar
- 2D Plotly charts
- Interactive timeline
- Play/Pause controls
- Result metrics and data table
- CSV download
- PDF report download
- French or English academic PDF reports with a plotted curve and simulation data
- Safe custom expression parser (no `eval`)
- Automatic scientific analysis of simulation behavior, equations, numerical results, and conclusions
- Experiment-aware local text assistant with offline explanations
- Experiment-specific multiple-choice and numerical questions with automatic grading
- Repeatable physics challenges at three difficulty levels with an optional timer
- Side-by-side comparison of two simulations that vary exactly one parameter
- Local SQLite storage for named student profiles, saved experiments, and quiz scores

Student profile names are local labels, not password-protected accounts. Saved data is
stored in the ignored `data/vplab.sqlite3` file on the machine running Streamlit.
The optional text-only OpenAI chat remains available when an API key is configured;
local explanations and educational features do not require a key or internet access.
Audio recording, transcription, and speech synthesis have been removed.

## Tests

```powershell
python -m pytest -q
```
