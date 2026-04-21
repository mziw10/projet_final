const API_URL = "http://localhost:8000";

// Elements
const genreSelect = document.getElementById('track_genre');
const btnPredict = document.getElementById('btn-predict');
const loader = document.getElementById('loader');
const resultContent = document.getElementById('result-content');
const scoreEl = document.getElementById('score');
const badgeContainer = document.getElementById('badge-container');

// Sliders
const sliders = ['danceability', 'energy', 'valence'];
sliders.forEach(id => {
    const slider = document.getElementById(id);
    const valDisplay = document.getElementById(`${id}-val`);
    slider.addEventListener('input', () => {
        valDisplay.textContent = parseFloat(slider.value).toFixed(2);
    });
});

// Fetch Genres
async function fetchGenres() {
    try {
        const response = await fetch(`${API_URL}/genres`);
        const data = await response.json();
        data.genres.sort().forEach(genre => {
            const option = document.createElement('option');
            option.value = genre;
            option.textContent = genre.charAt(0).toUpperCase() + genre.slice(1);
            genreSelect.appendChild(option);
        });
    } catch (error) {
        console.error("Erreur chargement genres:", error);
    }
}

// Predict
btnPredict.addEventListener('click', async () => {
    // Show loader
    loader.style.display = 'block';
    resultContent.style.opacity = '0.3';
    btnPredict.disabled = true;

    const payload = {
        duration_ms: 210000, // Valeur par défaut
        explicit: false,
        danceability: parseFloat(document.getElementById('danceability').value),
        energy: parseFloat(document.getElementById('energy').value),
        key: 1,
        loudness: -5.0,
        mode: 1,
        speechiness: 0.05,
        acousticness: 0.1,
        instrumentalness: 0.0,
        liveness: 0.1,
        valence: parseFloat(document.getElementById('valence').value),
        tempo: parseFloat(document.getElementById('tempo').value),
        time_signature: 4,
        track_genre: genreSelect.value
    };

    try {
        const response = await fetch(`${API_URL}/predict`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });

        const result = await response.json();
        
        // Update UI
        scoreEl.textContent = result.predicted_popularity;
        badgeContainer.innerHTML = result.is_hit 
            ? '<span class="hit-badge hit-true">POTENTIEL HIT ⭐</span>' 
            : '<span class="hit-badge hit-false">NICHE 🎵</span>';
            
    } catch (error) {
        console.error("Erreur prédiction:", error);
        scoreEl.textContent = "ERR";
    } finally {
        loader.style.display = 'none';
        resultContent.style.opacity = '1';
        btnPredict.disabled = false;
    }
});

// Init
fetchGenres();
