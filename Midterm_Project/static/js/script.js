document.addEventListener('DOMContentLoaded', () => {
    // DOM Elements
    const dropZone = document.getElementById('drop-zone');
    const fileInput = document.getElementById('audio-file');
    const fileNameDisplay = document.getElementById('selected-file-name');
    const analyzeBtn = document.getElementById('analyze-btn');
    
    // Result Elements
    const loadingSpinner = document.getElementById('loading-spinner');
    const resultsContent = document.getElementById('results-content');
    const plotContainer = document.getElementById('plot-container');
    const fetchMetricsBtn = document.getElementById('fetch-metrics-btn');
    const metricsLoading = document.getElementById('metrics-loading');
    const metricsContent = document.getElementById('metrics-content');

    let selectedFile = null;

    // --- Drag and Drop Logic --- //
    dropZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropZone.classList.add('dragover');
    });

    dropZone.addEventListener('dragleave', () => {
        dropZone.classList.remove('dragover');
    });

    dropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropZone.classList.remove('dragover');
        if (e.dataTransfer.files.length) {
            handleFileSelection(e.dataTransfer.files[0]);
        }
    });

    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length) {
            handleFileSelection(e.target.files[0]);
        }
    });

    function handleFileSelection(file) {
        if (!file.name.toLowerCase().endsWith('.wav')) {
            alert('Please select a valid .wav file.');
            return;
        }
        selectedFile = file;
        fileNameDisplay.textContent = `Selected: ${file.name}`;
        fileNameDisplay.classList.remove('hidden');
        analyzeBtn.disabled = false;
        
        // Reset results UI
        resultsContent.classList.add('hidden');
        plotContainer.classList.add('hidden');
    }

    // --- Analyze API Call --- //
    analyzeBtn.addEventListener('click', async () => {
        if (!selectedFile) return;

        // UI State
        analyzeBtn.disabled = true;
        resultsContent.classList.add('hidden');
        plotContainer.classList.add('hidden');
        loadingSpinner.classList.remove('hidden');

        const formData = new FormData();
        formData.append('audio', selectedFile);

        try {
            const response = await fetch('/analyze', {
                method: 'POST',
                body: formData
            });
            const data = await response.json();

            if (!response.ok) {
                throw new Error(data.error || 'Failed to process audio');
            }

            // Populate Results
            document.getElementById('res-gender').textContent = data.pred_gender;
            
            // Handle cases where avg_f0 is 0
            if (data.avg_f0 > 0) {
                document.getElementById('res-f0').innerHTML = `${data.avg_f0.toFixed(2)} <span>Hz</span>`;
                document.getElementById('res-f0-std').innerHTML = `${data.std_f0.toFixed(2)} <span>Hz</span>`;
            } else {
                document.getElementById('res-f0').innerHTML = `Unvoiced`;
                document.getElementById('res-f0-std').innerHTML = `--`;
            }

            document.getElementById('res-zcr').innerHTML = `${data.avg_zcr.toFixed(2)} <span>cps</span>`;
            document.getElementById('res-fft').innerHTML = `${data.fft_harmonic.toFixed(2)} <span>Hz</span>`;

            // Display plot
            if (data.plot_url) {
                // adding timestamp to bypass browser caching
                document.getElementById('res-plot').src = `${data.plot_url}?t=${new Date().getTime()}`;
                plotContainer.classList.remove('hidden');
            }

            resultsContent.classList.remove('hidden');

        } catch (error) {
            alert(`Error: ${error.message}`);
        } finally {
            loadingSpinner.classList.add('hidden');
            analyzeBtn.disabled = false;
        }
    });

    // --- Master Dashboard Trigger --- //
    fetchMetricsBtn.addEventListener('click', async () => {
        metricsContent.classList.add('hidden');
        metricsLoading.classList.remove('hidden');
        fetchMetricsBtn.disabled = true;
        fetchMetricsBtn.textContent = 'Iterating Dataset...';

        try {
            const response = await fetch('/run-analysis', { method: 'POST' });
            const data = await response.json();

            if (data.status === 'error' || data.error) {
                throw new Error(data.error || "Backend could not calculate metrics.");
            }

            // Populate Hero Overview
            document.getElementById('overall-acc').textContent = `${data.accuracy.toFixed(2)}%`;
            document.getElementById('total-processed-files').textContent = `${data.total_files} files globally processed from metadata`;

            // Populate Confusion Matrix Table
            const confBody = document.getElementById('confusion-body');
            confBody.innerHTML = '';
            
            // We'll map true classes to rows, pred classes to cols
            const classes = ['male', 'woman', 'child'];
            
            classes.forEach(trueClass => {
                const rowData = data.confusion_matrix[trueClass];
                const tr = document.createElement('tr');
                tr.innerHTML = `
                    <td class="capitalize"><strong>${trueClass}</strong></td>
                    <td>${rowData.male || 0}</td>
                    <td>${rowData.woman || 0}</td>
                    <td>${rowData.child || 0}</td>
                `;
                confBody.appendChild(tr);
            });

            // Populate Class Stats
            const statsBody = document.getElementById('stats-body');
            statsBody.innerHTML = '';
            
            classes.forEach(predClass => {
                const stdF0 = data.std_f0_by_class[predClass];
                const avgF0 = data.avg_f0_by_class[predClass];
                const totalSamples = data.total_samples_by_class[predClass];
                const successRate = data.success_by_class[predClass];
                
                const tr = document.createElement('tr');
                tr.innerHTML = `
                    <td class="capitalize">${predClass}</td>
                    <td>${totalSamples > 0 ? totalSamples : 0}</td>
                    <td>${avgF0 > 0 ? avgF0.toFixed(2) : '-'}</td>
                    <td>${stdF0 > 0 ? stdF0.toFixed(2) : '-'}</td>
                    <td>${successRate > 0 ? successRate.toFixed(2) + '%' : (totalSamples > 0 ? '0.00%' : '-')}</td>
                `;
                statsBody.appendChild(tr);
            });

            metricsContent.classList.remove('hidden');

        } catch (error) {
            alert(`Error: ${error.message}`);
        } finally {
            metricsLoading.classList.add('hidden');
            fetchMetricsBtn.disabled = false;
            fetchMetricsBtn.textContent = '🚀 Run Dataset Accuracy Analysis';
        }
    });
});
