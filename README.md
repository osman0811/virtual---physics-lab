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

- French and English experiment interface
- Parameter sidebar
- 2D Plotly charts
- Interactive timeline
- Play/Pause controls
- Result metrics and data table
- CSV download
- PDF report download
- Safe custom expression parser (no `eval`)
- Automatic scientific analysis of simulation behavior, equations, numerical results, and conclusions
- Experiment-aware physics assistant with offline text guidance
- Optional AI chat, recorded voice questions, and spoken replies using an API key from
  the `OPENAI_API_KEY` environment variable or `.streamlit/secrets.toml` (never enter a key
  in the app UI)

Voice transcription and AI-generated answers require network access and a configured
OpenAI API key. Text assistant guidance remains available without one.

## Tests

```powershell
python -m pytest -q
```
