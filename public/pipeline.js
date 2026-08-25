(() => {
  function openPipeline() {
    document.querySelector('#page-title').textContent = 'AI Pipeline';
    document.querySelector('#crumb').textContent = 'END-TO-END ML WORKFLOW';
    document.querySelectorAll('#nav button').forEach(b => b.classList.toggle('active', b.dataset.page === 'AI Pipeline'));
    const model = D.models.find(x => x.best);
    document.querySelector('#app').innerHTML = `<section class="hero"><p class="eyebrow">FROM RAW OPERATIONS TO ACTIONABLE DECISIONS</p><h2>ENERGYWISE AI PIPELINE</h2><p>A transparent, real-data machine-learning workflow built for the industrial energy use case.</p></section><section class="card"><div class="pipeline-flow"><div><b>01</b><span>CSV Dataset</span><small>${D.stats.records.toLocaleString()} real records loaded</small></div><i>→</i><div><b>02</b><span>Data Cleaning</span><small>Valid targets retained; numeric values handled safely</small></div><i>→</i><div><b>03</b><span>Feature Engineering</span><small>Hour, day, month, weekday and weekend derived</small></div><i>→</i><div><b>04</b><span>Encoding</span><small>Machine, operation, shift and mode one-hot encoded</small></div><i>→</i><div><b>05</b><span>80 / 20 Split</span><small>Reproducible holdout evaluation</small></div><i>→</i><div><b>06</b><span>ML Training</span><small>Linear Regression · Decision Tree · Random Forest</small></div><i>→</i><div><b>07</b><span>Evaluation</span><small>MAE · RMSE · R² · MAPE</small></div><i>→</i><div><b>08</b><span>Prediction</span><small>${model.model} selected automatically</small></div><i>→</i><div><b>09</b><span>Anomaly Detection</span><small>IQR high-energy flags</small></div><i>→</i><div><b>10</b><span>Optimization</span><small>What-if simulator and AI recommendations</small></div></div></section><section class="grid three" style="margin-top:17px"><article class="card"><span class="label">Leakage protection</span><h2>Target excluded</h2><p class="sub"><b>energy_kWh</b> and <b>forecast_energy_kWh</b> are not used as model inputs.</p></article><article class="card"><span class="label">Best trained model</span><h2>${model.model}</h2><p class="sub">MAE ${model.MAE} · RMSE ${model.RMSE} · R² ${model.R2} · MAPE ${model.MAPE}%</p></article><article class="card"><span class="label">Outcome</span><h2>Energy intelligence</h2><p class="sub">Predict demand, identify abnormal consumption, and test energy-saving scenarios.</p></article></section>`;
  }
  const timer = setInterval(() => {
    const nav = document.querySelector('#nav');
    if (!nav || !nav.children.length || typeof D === 'undefined') return;
    clearInterval(timer);
    const button = document.createElement('button');
    button.dataset.page = 'AI Pipeline'; button.textContent = '◇  AI Pipeline';
    button.addEventListener('click', openPipeline); nav.insertBefore(button, nav.children[1]);
  }, 50);
})();
