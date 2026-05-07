const fields = [
  "HighBP", "HighChol", "CholCheck", "BMI", "Smoker", "Stroke",
  "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
  "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "GenHlth",
  "MentHlth", "PhysHlth", "DiffWalk", "Sex", "Age", "Education", "Income"
];

const form = document.getElementById("predict-form");
const resultSection = document.getElementById("result");
const resultText = document.getElementById("result-text");
const feedbackText = document.getElementById("feedback-text");
let latestPredictionId = null;

fields.forEach((field) => {
  const wrapper = document.createElement("div");
  const label = document.createElement("label");
  label.innerText = field;
  const input = document.createElement("input");
  input.name = field;
  input.type = "number";
  input.step = "any";
  input.required = true;
  input.value = "0";
  wrapper.appendChild(label);
  wrapper.appendChild(input);
  form.appendChild(wrapper);
});

document.getElementById("predict-btn").addEventListener("click", async () => {
  const payload = {};
  fields.forEach((f) => {
    payload[f] = Number(form.querySelector(`input[name='${f}']`).value);
  });
  const response = await fetch("/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await response.json();
  if (!response.ok) {
    resultText.innerText = JSON.stringify(data, null, 2);
    resultSection.classList.remove("hidden");
    return;
  }
  latestPredictionId = data.prediction_id;
  resultText.innerText = JSON.stringify(data, null, 2);
  resultSection.classList.remove("hidden");
});

document.getElementById("feedback-btn").addEventListener("click", async () => {
  if (!latestPredictionId) return;
  const actualLabel = Number(document.querySelector("input[name='actual']:checked").value);
  const response = await fetch("/feedback", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ prediction_id: latestPredictionId, actual_label: actualLabel }),
  });
  const data = await response.json();
  feedbackText.innerText = JSON.stringify(data, null, 2);
});
