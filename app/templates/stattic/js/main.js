document.addEventListener("DOMContentLoaded", () => {
  const predictBtn = document.getElementById("predictBtn");
  const spinner = document.getElementById("spinner");
  const errorBanner = document.getElementById("errorBanner");

  predictBtn.addEventListener("click", async () => {
    const title = document.getElementById("titleInput").value;
    const description = document.getElementById("descInput").value;
    const model = document.getElementById("modelSelect").value;

    // UI Loading State
    errorBanner.textContent = "";
    predictBtn.disabled = true;
    spinner.style.display = "block";
    document.getElementById("resultsContainer").classList.add("hidden");

    try {
      const response = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title, description, model }),
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.error || "Failed to fetch prediction.");
      }

      displayResults(data);
    } catch (error) {
      errorBanner.textContent = error.message;
    } finally {
      // Reset UI State
      predictBtn.disabled = false;
      spinner.style.display = "none";
    }
  });

  function displayResults(data) {
    const resultsContainer = document.getElementById("resultsContainer");
    const mainCat = document.getElementById("mainCategory");
    const mainBar = document.getElementById("mainConfidenceBar");
    const mainText = document.getElementById("mainConfidenceText");
    const top3List = document.getElementById("top3List");

    // Main Result
    mainCat.textContent = data.top_prediction.category;
    const confidencePercent = (data.top_prediction.confidence * 100).toFixed(1);

    mainBar.innerHTML = ""; // clear old
    const fill = document.createElement("div");
    fill.style.height = "100%";
    fill.style.width = "0%";
    fill.style.background = "var(--success)";
    fill.style.transition = "width 0.8s ease-out";
    mainBar.appendChild(fill);

    mainText.textContent = `${confidencePercent}% Confidence`;

    // Trigger animation for bar
    setTimeout(() => {
      fill.style.width = `${confidencePercent}%`;
    }, 100);

    // Top 3 List
    top3List.innerHTML = "";
    data.top_3.forEach((item, index) => {
      const li = document.createElement("li");
      const conf = (item.confidence * 100).toFixed(1);
      li.innerHTML = `
                <span class="cat-name">${index + 1}. ${item.category}</span>
                <span class="cat-conf">${conf}%</span>
            `;
      top3List.appendChild(li);
    });

    resultsContainer.classList.remove("hidden");
  }
});
