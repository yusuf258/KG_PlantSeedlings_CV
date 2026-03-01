@echo off
chcp 65001 > nul
echo Starting 19_PlantSeedlings_CV on port 8519...
cd /d "C:\Users\Yusuf\Veri Bilimi Projeleri\Homework\KagglePro_v2\19_PlantSeedlings_CV"
streamlit run streamlit_app.py --server.port=8519 --server.headless false
pause
