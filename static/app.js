/* ============================================================
   DiabetesCheck — App Logic
   Handles: tab navigation, form rendering, predict, feedback
   ============================================================ */

// ── Field Definitions ────────────────────────────────────────

const FIELD_GROUPS = {
  personal: [
    {
      key: "Sex", type: "toggle",
      label: "Giới tính", desc: "0 = Nữ, 1 = Nam",
      offLabel: "Nữ", onLabel: "Nam"
    },
    {
      key: "Age", type: "select",
      label: "Nhóm tuổi",
      options: [
        [1,"18–24 tuổi"],[2,"25–29 tuổi"],[3,"30–34 tuổi"],
        [4,"35–39 tuổi"],[5,"40–44 tuổi"],[6,"45–49 tuổi"],
        [7,"50–54 tuổi"],[8,"55–59 tuổi"],[9,"60–64 tuổi"],
        [10,"65–69 tuổi"],[11,"70–74 tuổi"],[12,"75–79 tuổi"],
        [13,"80 tuổi trở lên"]
      ]
    },
    {
      key: "BMI", type: "slider",
      label: "Chỉ số BMI", min: 10, max: 70, step: 0.5, defaultVal: 25,
      hint: "Cân nặng (kg) / chiều cao² (m²)"
    },
    {
      key: "Education", type: "select",
      label: "Trình độ học vấn",
      options: [
        [1,"Chưa học xong cấp 1"],[2,"Tốt nghiệp cấp 1"],
        [3,"Một phần cấp 2"],[4,"Tốt nghiệp cấp 2/THPT"],
        [5,"Một phần đại học"],[6,"Tốt nghiệp đại học trở lên"]
      ]
    },
    {
      key: "Income", type: "select",
      label: "Mức thu nhập hàng năm",
      options: [
        [1,"Dưới $10,000"],[2,"$10,000 – $15,000"],
        [3,"$15,000 – $20,000"],[4,"$20,000 – $25,000"],
        [5,"$25,000 – $35,000"],[6,"$35,000 – $50,000"],
        [7,"$50,000 – $75,000"],[8,"Trên $75,000"]
      ]
    },
  ],

  cardio: [
    {
      key: "HighBP", type: "toggle",
      label: "Huyết áp cao", desc: "Đã được chẩn đoán cao huyết áp",
      offLabel: "Không", onLabel: "Có"
    },
    {
      key: "HighChol", type: "toggle",
      label: "Cholesterol cao", desc: "Mức cholesterol máu cao bất thường",
      offLabel: "Không", onLabel: "Có"
    },
    {
      key: "CholCheck", type: "toggle",
      label: "Kiểm tra Cholesterol", desc: "Đã kiểm tra trong 5 năm gần đây",
      offLabel: "Chưa kiểm tra", onLabel: "Đã kiểm tra"
    },
    {
      key: "Stroke", type: "toggle",
      label: "Tiền sử đột quỵ", desc: "Đã từng bị đột quỵ não",
      offLabel: "Chưa từng", onLabel: "Đã từng"
    },
    {
      key: "HeartDiseaseorAttack", type: "toggle",
      label: "Bệnh tim / Nhồi máu cơ tim", desc: "Tiền sử bệnh mạch vành hoặc nhồi máu cơ tim",
      offLabel: "Chưa từng", onLabel: "Đã từng"
    },
  ],

  lifestyle: [
    {
      key: "Smoker", type: "toggle",
      label: "Hút thuốc lá", desc: "Đã hút ≥ 100 điếu trong suốt cuộc đời",
      offLabel: "Không", onLabel: "Có"
    },
    {
      key: "HvyAlcoholConsump", type: "toggle",
      label: "Uống nhiều rượu bia", desc: "Nam ≥ 14 ly/tuần, Nữ ≥ 7 ly/tuần",
      offLabel: "Không", onLabel: "Có"
    },
    {
      key: "PhysActivity", type: "toggle",
      label: "Hoạt động thể chất", desc: "Có vận động thể lực ngoài công việc (30 ngày qua)",
      offLabel: "Không", onLabel: "Có"
    },
    {
      key: "Fruits", type: "toggle",
      label: "Ăn trái cây hàng ngày", desc: "Tiêu thụ ít nhất 1 phần trái cây mỗi ngày",
      offLabel: "Không", onLabel: "Có"
    },
    {
      key: "Veggies", type: "toggle",
      label: "Ăn rau xanh hàng ngày", desc: "Tiêu thụ ít nhất 1 phần rau mỗi ngày",
      offLabel: "Không", onLabel: "Có"
    },
  ],

  health: [
    {
      key: "GenHlth", type: "select",
      label: "Tự đánh giá sức khoẻ tổng quát",
      options: [
        [1,"⭐⭐⭐⭐⭐ Tuyệt vời"],[2,"⭐⭐⭐⭐ Rất tốt"],
        [3,"⭐⭐⭐ Tốt"],[4,"⭐⭐ Kém"],[5,"⭐ Rất kém"]
      ]
    },
    {
      key: "MentHlth", type: "slider",
      label: "Số ngày sức khoẻ tâm thần kém", min: 0, max: 30, step: 1, defaultVal: 0,
      hint: "Trong 30 ngày qua (ngày stress, trầm cảm, lo âu)"
    },
    {
      key: "PhysHlth", type: "slider",
      label: "Số ngày sức khoẻ thể chất kém", min: 0, max: 30, step: 1, defaultVal: 0,
      hint: "Trong 30 ngày qua (ngày bệnh hoặc bị thương)"
    },
    {
      key: "DiffWalk", type: "toggle",
      label: "Khó khăn khi đi bộ / leo cầu thang", desc: "Gặp khó khăn nghiêm trọng khi di chuyển",
      offLabel: "Không", onLabel: "Có"
    },
    {
      key: "AnyHealthcare", type: "toggle",
      label: "Có bảo hiểm y tế", desc: "Bao gồm bảo hiểm sức khoẻ, Medicare, Medicaid",
      offLabel: "Không", onLabel: "Có"
    },
    {
      key: "NoDocbcCost", type: "toggle",
      label: "Không đi khám vì chi phí", desc: "Cần khám nhưng không đủ tiền trong 12 tháng qua",
      offLabel: "Không", onLabel: "Có"
    },
  ],
};

const ALL_KEYS = [
  ...FIELD_GROUPS.personal.map(f => f.key),
  ...FIELD_GROUPS.cardio.map(f => f.key),
  ...FIELD_GROUPS.lifestyle.map(f => f.key),
  ...FIELD_GROUPS.health.map(f => f.key),
];

// ── Render Helpers ────────────────────────────────────────────

function renderToggle(field) {
  const id = `field-${field.key}`;
  return `
    <div class="field-group" data-field="${field.key}">
      <div class="field-label">${field.label}</div>
      <div class="toggle-row">
        <div class="toggle-info">
          <span class="toggle-name" id="${id}-name">${field.offLabel || "Không"}</span>
          <span class="toggle-desc">${field.desc || ""}</span>
        </div>
        <label class="toggle-switch" aria-label="${field.label}">
          <input type="checkbox" id="${id}" data-key="${field.key}"
                 data-off="${field.offLabel || "Không"}" data-on="${field.onLabel || "Có"}" />
          <span class="toggle-track"></span>
        </label>
      </div>
    </div>`;
}

function renderSlider(field) {
  const id = `field-${field.key}`;
  const dv = field.defaultVal ?? field.min;
  return `
    <div class="field-group" data-field="${field.key}">
      <div class="field-label">${field.label}</div>
      <div class="slider-wrap">
        <div class="slider-header">
          <span class="field-hint">${field.hint || ""}</span>
          <span class="slider-val-badge" id="${id}-badge">${dv}</span>
        </div>
        <input type="range" id="${id}" data-key="${field.key}"
               min="${field.min}" max="${field.max}" step="${field.step}" value="${dv}" />
        <div class="slider-labels"><span>${field.min}</span><span>${field.max}</span></div>
      </div>
    </div>`;
}

function renderSelect(field) {
  const id = `field-${field.key}`;
  const opts = field.options.map(([v, l]) => `<option value="${v}">${l}</option>`).join('');
  return `
    <div class="field-group" data-field="${field.key}">
      <div class="field-label">${field.label}</div>
      <div class="select-wrap">
        <select id="${id}" data-key="${field.key}" class="field-select">${opts}</select>
      </div>
    </div>`;
}

function renderField(field) {
  if (field.type === "toggle") return renderToggle(field);
  if (field.type === "slider") return renderSlider(field);
  if (field.type === "select") return renderSelect(field);
  return '';
}

function mountGroup(groupId, fields) {
  const grid = document.getElementById(`grid-${groupId}`);
  if (!grid) return;
  grid.innerHTML = fields.map(renderField).join('');
  // Wire up toggles
  grid.querySelectorAll('input[type="checkbox"]').forEach(cb => {
    const nameEl = document.getElementById(`field-${cb.dataset.key}-name`);
    cb.addEventListener('change', () => {
      if (nameEl) nameEl.textContent = cb.checked ? (cb.dataset.on || "Có") : (cb.dataset.off || "Không");
    });
  });
  // Wire up sliders
  grid.querySelectorAll('input[type="range"]').forEach(sl => {
    const badge = document.getElementById(`field-${sl.dataset.key}-badge`);
    sl.addEventListener('input', () => { if (badge) badge.textContent = sl.value; });
  });
}

// ── Tab Navigation ────────────────────────────────────────────

const TABS = ["personal","cardio","lifestyle","health"];

function activateTab(tabId) {
  TABS.forEach(t => {
    document.getElementById(`tab-${t}`).classList.toggle('active', t === tabId);
    const btn = document.querySelector(`[data-tab="${t}"]`);
    if (btn) {
      btn.classList.toggle('active', t === tabId);
      btn.setAttribute('aria-selected', t === tabId);
    }
  });
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

document.querySelectorAll('[data-tab]').forEach(btn => {
  btn.addEventListener('click', () => activateTab(btn.dataset.tab));
});
document.querySelectorAll('[data-next]').forEach(btn => {
  btn.addEventListener('click', () => activateTab(btn.dataset.next));
});
document.querySelectorAll('[data-prev]').forEach(btn => {
  btn.addEventListener('click', () => activateTab(btn.dataset.prev));
});

// ── Mount All Groups ──────────────────────────────────────────
Object.entries(FIELD_GROUPS).forEach(([group, fields]) => mountGroup(group, fields));

// ── Collect Payload ───────────────────────────────────────────

function collectPayload() {
  const payload = {};
  ALL_KEYS.forEach(key => {
    const el = document.querySelector(`[data-key="${key}"]`);
    if (!el) { payload[key] = 0; return; }
    if (el.type === "checkbox") payload[key] = el.checked ? 1 : 0;
    else payload[key] = Number(el.value);
  });
  return payload;
}

// ── Predict ───────────────────────────────────────────────────

let latestPredictionId = null;

const RESULT_CONFIG = {
  0: { cls: "healthy",    iconSrc: "/static/icons/ok-hand-svgrepo-com.svg",  label: "Không có nguy cơ / Thai kỳ", sub: "Kết quả cho thấy không có dấu hiệu tiểu đường đáng lo ngại." },
  1: { cls: "prediabetes",iconSrc: "/static/icons/alert-svgrepo-com.svg",    label: "Tiền tiểu đường",            sub: "Có dấu hiệu nguy cơ. Nên điều chỉnh lối sống và theo dõi định kỳ." },
  2: { cls: "diabetes",   iconSrc: "/static/icons/not-ok-svgrepo-com.svg",   label: "Nguy cơ Tiểu đường cao",     sub: "Cần thăm khám bác sĩ để xét nghiệm và xác nhận chẩn đoán chính xác." },
};

document.getElementById("predict-btn").addEventListener("click", async () => {
  const btn = document.getElementById("predict-btn");
  const label = document.getElementById("btn-label");
  const spinner = document.getElementById("btn-spinner");

  btn.disabled = true;
  label.classList.add("hidden");
  spinner.classList.remove("hidden");

  try {
    const payload = collectPayload();
    const res = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();

    if (!res.ok) {
      alert("Lỗi: " + (data.detail || JSON.stringify(data)));
      return;
    }

    latestPredictionId = data.prediction_id;
    renderResult(data);

  } catch (e) {
    alert("Không thể kết nối đến server. Vui lòng thử lại.");
  } finally {
    btn.disabled = false;
    label.classList.remove("hidden");
    spinner.classList.add("hidden");
  }
});

function renderResult(data) {
  const pred = data.predicted_label;
  const probs = data.probabilities || {};
  const cfg = RESULT_CONFIG[pred] || RESULT_CONFIG[0];

  // Header
  const header = document.getElementById("result-header");
  header.className = `result-header ${cfg.cls}`;
  const iconImg = document.getElementById("result-icon-img");
  if (iconImg) iconImg.src = cfg.iconSrc;
  document.getElementById("result-label-text").textContent = cfg.label;
  document.getElementById("result-sub").textContent = cfg.sub;

  // Probability bars (animate after paint)
  setTimeout(() => {
    [0, 1, 2].forEach(i => {
      const p = (probs[String(i)] ?? 0) * 100;
      document.getElementById(`pct-${i}`).textContent = p.toFixed(1) + "%";
      document.getElementById(`bar-${i}`).style.width = p.toFixed(1) + "%";
    });
  }, 80);

  document.getElementById("pred-id-val").textContent = data.prediction_id;

  // Show section
  const section = document.getElementById("result-section");
  section.classList.remove("hidden");
  section.scrollIntoView({ behavior: "smooth", block: "start" });

  // Reset feedback
  document.querySelectorAll("input[name='actual_label']").forEach(r => r.checked = false);
  const msg = document.getElementById("feedback-msg");
  msg.className = "feedback-msg";
  msg.textContent = "";
}

// ── Feedback ──────────────────────────────────────────────────

document.getElementById("feedback-btn").addEventListener("click", async () => {
  const msg = document.getElementById("feedback-msg");
  if (!latestPredictionId) {
    showMsg(msg, "Vui lòng thực hiện dự đoán trước khi gửi phản hồi.", "error");
    return;
  }
  const selected = document.querySelector("input[name='actual_label']:checked");
  if (!selected) {
    showMsg(msg, "Vui lòng chọn một chẩn đoán thực tế trước khi xác nhận.", "error");
    return;
  }
  try {
    const res = await fetch("/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prediction_id: latestPredictionId, actual_label: Number(selected.value) }),
    });
    const data = await res.json();
    if (res.ok && data.saved) {
      const match = data.is_mismatch ? "⚠️ Kết quả mô hình không khớp với chẩn đoán thực tế." : "✅ Kết quả mô hình khớp với chẩn đoán thực tế.";
      showMsg(msg, `Cảm ơn! Phản hồi đã được lưu. ${match}`, "success");
    } else {
      showMsg(msg, "Đã xảy ra lỗi khi gửi phản hồi.", "error");
    }
  } catch {
    showMsg(msg, "Không thể kết nối đến server.", "error");
  }
});

function showMsg(el, text, type) {
  el.textContent = text;
  el.className = `feedback-msg show ${type}`;
}

// ── Reset ─────────────────────────────────────────────────────

document.getElementById("reset-btn").addEventListener("click", () => {
  document.getElementById("result-section").classList.add("hidden");
  latestPredictionId = null;
  activateTab("personal");
});
