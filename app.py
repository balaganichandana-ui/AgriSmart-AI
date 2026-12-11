
from pathlib import Path

import joblib
import numpy as np
from flask import Flask, render_template, request

from crop_info import CROP_INFO


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "crop_pipeline.joblib"

FEATURES = [
    "N", "P", "K", "temperature",
    "humidity", "ph", "rainfall"
]

app = Flask(__name__)
model = joblib.load(MODEL_PATH)


# --------------------------------------------------
# FERTILIZER HELPER
# --------------------------------------------------

def fertilizer(name, nutrient, purpose):
    return {
        "name": name,
        "nutrient": nutrient,
        "purpose": purpose
    }


# --------------------------------------------------
# CROP-SPECIFIC FERTILIZER RECOMMENDATIONS
# --------------------------------------------------

CROP_FERTILIZER_INFO = {

    "rice": {
        "focus": "Rice nutrition focuses on nitrogen for tillering, phosphorus for root establishment and potassium for crop health.",
        "fertilizers": [
            fertilizer("Urea", "Nitrogen (N)", "Supports tillering and leaf growth."),
            fertilizer("DAP or SSP", "Phosphorus (P)", "Provides phosphorus for early root establishment."),
            fertilizer("Zinc Sulphate", "Zinc (Zn)", "Consider only where zinc deficiency is confirmed.")
        ]
    },

    "maize": {
        "focus": "Maize needs balanced nutrition, particularly nitrogen during vegetative growth and phosphorus during early establishment.",
        "fertilizers": [
            fertilizer("Urea", "Nitrogen (N)", "Supports leaf area and vegetative growth."),
            fertilizer("DAP", "Nitrogen and Phosphorus (N and P)", "Provides nutrients for early root development."),
            fertilizer("MOP", "Potassium (K)", "Supports water regulation and crop development.")
        ]
    },

    "cotton": {
        "focus": "Cotton nutrition supports vegetative growth, flowering and boll development. Sulphur and potassium may also be important depending on soil conditions.",
        "fertilizers": [
            fertilizer("Urea", "Nitrogen (N)", "Supports vegetative growth."),
            fertilizer("SSP", "Phosphorus and Sulphur (P and S)", "Provides phosphorus and sulphur."),
            fertilizer("MOP", "Potassium (K)", "Supports crop development and boll growth.")
        ]
    },

    "sugarcane": {
        "focus": "Sugarcane has a long growth period and requires balanced nutrition for cane growth and development.",
        "fertilizers": [
            fertilizer("Urea", "Nitrogen (N)", "Supports cane and leaf growth."),
            fertilizer("SSP", "Phosphorus and Sulphur (P and S)", "Can supply phosphorus and sulphur."),
            fertilizer("MOP", "Potassium (K)", "Supports crop growth and water regulation.")
        ]
    },

    "wheat": {
        "focus": "Wheat nutrition supports tillering, root development and grain formation.",
        "fertilizers": [
            fertilizer("Urea", "Nitrogen (N)", "Supports tillering and canopy development."),
            fertilizer("DAP", "Nitrogen and Phosphorus (N and P)", "Supports early crop establishment."),
            fertilizer("MOP", "Potassium (K)", "Consider when soil testing indicates a potassium requirement.")
        ]
    },

    "chickpea": {
        "focus": "Chickpea is a legume. Phosphorus and effective root nodulation are important. Avoid excessive nitrogen.",
        "fertilizers": [
            fertilizer("Rhizobium Biofertilizer", "Biological nitrogen fixation", "Supports beneficial root nodulation."),
            fertilizer("SSP", "Phosphorus and Sulphur (P and S)", "Provides phosphorus for root development."),
            fertilizer("Gypsum", "Calcium and Sulphur", "Consider when soil testing identifies a requirement.")
        ]
    },

    "kidneybeans": {
        "focus": "Kidney bean is a legume. Balanced phosphorus and potassium nutrition supports root development and pod formation.",
        "fertilizers": [
            fertilizer("Rhizobium Biofertilizer", "Biological nitrogen fixation", "Supports root nodulation."),
            fertilizer("SSP", "Phosphorus and Sulphur (P and S)", "Supports early root growth."),
            fertilizer("MOP", "Potassium (K)", "Consider where soil potassium is insufficient.")
        ]
    },

    "pigeonpeas": {
        "focus": "Pigeon pea is a deep-rooted legume. Phosphorus, effective nodulation and balanced nutrients support crop development.",
        "fertilizers": [
            fertilizer("Rhizobium Biofertilizer", "Biological nitrogen fixation", "Supports beneficial root nodulation."),
            fertilizer("SSP", "Phosphorus and Sulphur (P and S)", "Provides phosphorus and may contribute sulphur."),
            fertilizer("Gypsum", "Calcium and Sulphur", "Consider when soil analysis identifies a deficiency.")
        ]
    },

    "mothbeans": {
        "focus": "Moth bean is a drought-tolerant legume. Phosphorus and biological nitrogen fixation are relevant to its nutrition.",
        "fertilizers": [
            fertilizer("Rhizobium Biofertilizer", "Biological nitrogen fixation", "Supports root nodulation."),
            fertilizer("SSP", "Phosphorus and Sulphur (P and S)", "Supports root establishment."),
            fertilizer("MOP", "Potassium (K)", "Consider if soil testing indicates a requirement.")
        ]
    },

    "mungbean": {
        "focus": "Mung bean is a short-duration legume. Phosphorus and nodulation support flowering and pod development.",
        "fertilizers": [
            fertilizer("Rhizobium Biofertilizer", "Biological nitrogen fixation", "Supports beneficial root nodulation."),
            fertilizer("SSP", "Phosphorus and Sulphur (P and S)", "Supports root growth and crop establishment."),
            fertilizer("Zinc Sulphate", "Zinc (Zn)", "Consider only when zinc deficiency is diagnosed.")
        ]
    },

    "blackgram": {
        "focus": "Black gram is a legume. Phosphorus and effective nodulation support root growth and pod development.",
        "fertilizers": [
            fertilizer("Rhizobium Biofertilizer", "Biological nitrogen fixation", "Supports beneficial root nodulation."),
            fertilizer("SSP", "Phosphorus and Sulphur (P and S)", "Supports early crop development."),
            fertilizer("MOP", "Potassium (K)", "Use when soil analysis indicates insufficient potassium.")
        ]
    },

    "lentil": {
        "focus": "Lentil is a legume. Phosphorus supports root development and nodulation, while balanced nutrition supports seed formation.",
        "fertilizers": [
            fertilizer("Rhizobium Biofertilizer", "Biological nitrogen fixation", "Supports symbiotic nitrogen fixation."),
            fertilizer("SSP", "Phosphorus and Sulphur (P and S)", "Supports root growth."),
            fertilizer("Gypsum", "Calcium and Sulphur", "Consider only where these nutrients are required.")
        ]
    },

    "banana": {
        "focus": "Banana has a substantial potassium requirement. Nitrogen and potassium management are important for plant growth and fruit development.",
        "fertilizers": [
            fertilizer("MOP", "Potassium (K)", "A common potassium source used in banana nutrition."),
            fertilizer("Urea", "Nitrogen (N)", "Provides nitrogen for leaf and plant growth."),
            fertilizer("Well-decomposed FYM or Compost", "Organic matter and multiple nutrients", "Supports soil organic matter and nutrient recycling.")
        ]
    },

    "mango": {
        "focus": "Mango nutrition depends on tree age, orchard conditions and growth stage. Organic matter and balanced nutrition are important.",
        "fertilizers": [
            fertilizer("Well-decomposed FYM or Vermicompost", "Organic matter and multiple nutrients", "Supports soil health and nutrient recycling."),
            fertilizer("Azotobacter Biofertilizer", "Biological nitrogen support", "May be considered as part of integrated nutrient management."),
            fertilizer("MOP", "Potassium (K)", "Provides potassium when required by soil and orchard conditions.")
        ]
    },

    "grapes": {
        "focus": "Grapes require balanced nutrition. Nitrogen and potassium management should account for vine growth and fruit development.",
        "fertilizers": [
            fertilizer("Urea", "Nitrogen (N)", "Provides nitrogen when vine growth requires it."),
            fertilizer("Potassium Sulphate (SOP)", "Potassium and Sulphur (K and S)", "A potassium source to consider in vineyard nutrition."),
            fertilizer("SSP", "Phosphorus and Sulphur (P and S)", "Can supply phosphorus where soil analysis identifies a need.")
        ]
    },

    "watermelon": {
        "focus": "Watermelon needs balanced nutrition. Potassium is important during fruit development, while nitrogen and phosphorus support plant establishment.",
        "fertilizers": [
            fertilizer("Potassium Sulphate (SOP)", "Potassium and Sulphur (K and S)", "Provides potassium for fruit development."),
            fertilizer("DAP", "Nitrogen and Phosphorus (N and P)", "Can supply phosphorus for early crop establishment."),
            fertilizer("Well-decomposed Compost", "Organic matter and multiple nutrients", "Supports soil structure and organic matter.")
        ]
    },

    "muskmelon": {
        "focus": "Muskmelon requires balanced nutrition. Potassium supports fruit development, while phosphorus supports root establishment.",
        "fertilizers": [
            fertilizer("Potassium Sulphate (SOP)", "Potassium and Sulphur (K and S)", "Provides potassium when required."),
            fertilizer("SSP", "Phosphorus and Sulphur (P and S)", "Supports root establishment."),
            fertilizer("Urea", "Nitrogen (N)", "Supports vegetative growth when needed.")
        ]
    },

    "apple": {
        "focus": "Apple orchard nutrition depends on tree age, rootstock, fruit load and soil conditions.",
        "fertilizers": [
            fertilizer("Well-decomposed FYM or Compost", "Organic matter and multiple nutrients", "Supports soil organic matter and orchard soil health."),
            fertilizer("Urea", "Nitrogen (N)", "Provides nitrogen when analysis indicates a requirement."),
            fertilizer("Potassium Sulphate (SOP)", "Potassium and Sulphur (K and S)", "A potassium source to consider based on orchard testing.")
        ]
    },

    "orange": {
        "focus": "Citrus nutrition supports canopy development, flowering and fruit growth. Management should consider tree age and soil conditions.",
        "fertilizers": [
            fertilizer("Urea", "Nitrogen (N)", "Supports canopy development when required."),
            fertilizer("MOP", "Potassium (K)", "Provides potassium for fruit and plant development."),
            fertilizer("Zinc Sulphate", "Zinc (Zn)", "Consider only when zinc deficiency is confirmed.")
        ]
    },

    "papaya": {
        "focus": "Papaya needs balanced nutrition during rapid plant growth and repeated fruit production.",
        "fertilizers": [
            fertilizer("Urea", "Nitrogen (N)", "Provides nitrogen for leaf and plant growth."),
            fertilizer("MOP", "Potassium (K)", "Provides potassium for fruit development."),
            fertilizer("Well-decomposed Compost", "Organic matter and multiple nutrients", "Supports soil organic matter and nutrient recycling.")
        ]
    },

    "coconut": {
        "focus": "Coconut nutrition depends on palm age, soil type, rainfall and yield. Potassium and organic matter are important considerations.",
        "fertilizers": [
            fertilizer("MOP", "Potassium (K)", "A commonly used potassium source in coconut nutrition."),
            fertilizer("Urea", "Nitrogen (N)", "Provides nitrogen for palm growth when required."),
            fertilizer("Well-decomposed FYM or Compost", "Organic matter and multiple nutrients", "Supports soil health and moisture retention.")
        ]
    },

    "pomegranate": {
        "focus": "Pomegranate nutrition should be adjusted to plant age, flowering cycle, fruit load and soil-test results.",
        "fertilizers": [
            fertilizer("Urea", "Nitrogen (N)", "Provides nitrogen for vegetative growth when required."),
            fertilizer("Potassium Sulphate (SOP)", "Potassium and Sulphur (K and S)", "A potassium source to consider during fruit development."),
            fertilizer("Well-decomposed FYM or Compost", "Organic matter and multiple nutrients", "Supports soil structure and organic nutrient recycling.")
        ]
    },

    "jute": {
        "focus": "Jute is a fibre crop. Nitrogen supports stem and leaf growth, while phosphorus and potassium support crop development.",
        "fertilizers": [
            fertilizer("Urea", "Nitrogen (N)", "Supports vegetative and stem growth."),
            fertilizer("SSP", "Phosphorus and Sulphur (P and S)", "Supports root establishment."),
            fertilizer("MOP", "Potassium (K)", "Supports plant health and crop development.")
        ]
    },

    "coffee": {
        "focus": "Coffee nutrition depends on plant age, shade, rainfall, soil acidity and fruiting stage.",
        "fertilizers": [
            fertilizer("Well-decomposed Compost or FYM", "Organic matter and multiple nutrients", "Supports soil organic matter and nutrient recycling."),
            fertilizer("Urea", "Nitrogen (N)", "Provides nitrogen for vegetative growth when required."),
            fertilizer("MOP", "Potassium (K)", "Provides potassium for plant and fruit development.")
        ]
    }
}


# --------------------------------------------------
# GENERAL FERTILIZER SAFETY PRECAUTIONS
# --------------------------------------------------

APPLICATION_PRECAUTIONS = [
    "Confirm nutrient requirements through a laboratory soil test.",
    "Follow fertilizer label instructions and local agricultural recommendations.",
    "Use biofertilizers compatible with the crop and follow their label directions.",
    "Consider crop age, growth stage, soil type and irrigation conditions.",
    "Avoid fertilizer runoff into nearby water bodies.",
    "Store fertilizers in a cool, dry and secure place."
]


# --------------------------------------------------
# BUILD FERTILIZER ADVICE FOR TOP PREDICTED CROP
# --------------------------------------------------

def build_crop_fertilizer_advice(crop_name):

    crop_key = (
        crop_name.strip()
        .lower()
        .replace(" ", "")
        .replace("-", "")
    )

    crop_advice = CROP_FERTILIZER_INFO.get(crop_key)

    if crop_advice is None:

        crop_advice = {
            "focus": (
                "Crop-specific nutrient guidance is not available "
                "in this prototype. Use soil-test results and local "
                "agricultural advice."
            ),

            "fertilizers": [
                fertilizer(
                    "Soil-test-based fertilizer",
                    "As identified by laboratory analysis",
                    "Select a nutrient source only after identifying the actual deficiency."
                ),

                fertilizer(
                    "Well-decomposed FYM or Compost",
                    "Organic matter and multiple nutrients",
                    "Can be considered as part of integrated nutrient management."
                )
            ]
        }

    return {
        "crop": crop_name.title(),
        "focus": crop_advice["focus"],
        "fertilizers": crop_advice["fertilizers"],
        "application_precautions": APPLICATION_PRECAUTIONS,

        "disclaimer": (
            "These are general educational fertilizer-source suggestions, "
            "not a field-specific fertilizer prescription. The model prediction "
            "does not establish actual nutrient requirements. Fertilizer type, "
            "quantity, timing and method must be decided using a laboratory "
            "soil test, crop growth stage, field area and local agricultural "
            "recommendations. No fertilizer dosage is calculated."
        )
    }


# --------------------------------------------------
# DASHBOARD RENDER FUNCTION
# --------------------------------------------------

def render_dashboard(
    result=None,
    error=None,
    values=None,
    crop_fertilizer_advice=None
):

    return render_template(
        "index.html",
        result=result,
        error=error,
        values=values or {},
        crop_fertilizer_advice=crop_fertilizer_advice
    )


# --------------------------------------------------
# HOME ROUTE
# --------------------------------------------------

@app.route("/", methods=["GET"])
def home():
    return render_dashboard()


# --------------------------------------------------
# CROP PREDICTION ROUTE
# --------------------------------------------------

@app.route("/predict", methods=["POST"])
def predict():

    values = {
        key: request.form.get(key, "").strip()
        for key in FEATURES
    }

    try:

        row = [float(values[key]) for key in FEATURES]

        if not np.isfinite(row).all():
            raise ValueError("Invalid input")

        if not (
            0 <= row[0] <= 140 and
            5 <= row[1] <= 145 and
            5 <= row[2] <= 205 and
            0 <= row[3] <= 50 and
            0 <= row[4] <= 100 and
            0 <= row[5] <= 14 and
            0 <= row[6] <= 350
        ):
            raise ValueError("Invalid range")

    except (TypeError, ValueError):

        return render_dashboard(
            error="Enter valid numeric values within the accepted ranges.",
            values=values
        ), 400

    # Get prediction probabilities
    probabilities = model.predict_proba([row])[0]

    # Get crop class names from the trained pipeline
    classes = model.named_steps["classifier"].classes_

    # Select top three predicted crops
    top_indices = np.argsort(probabilities)[::-1][:3]

    recommendations = []

    for i in top_indices:

        crop_name = str(classes[i]).lower()

        information = CROP_INFO.get(
            crop_name,
            {
                "category": "Agricultural crop",
                "climate": "Refer to local growing conditions",
                "soil": "Check local soil suitability",
                "water": "Based on crop requirements",
                "description": "Crop information unavailable."
            }
        )

        recommendations.append({
            "crop": crop_name.title(),
            "score": round(float(probabilities[i]) * 100, 1),
            "category": information["category"],
            "climate": information["climate"],
            "soil": information["soil"],
            "water": information["water"],
            "description": information["description"]
        })

    # --------------------------------------------------
    # FERTILIZER ADVICE ONLY FOR RANK 1 CROP
    # --------------------------------------------------

    predicted_crop = recommendations[0]["crop"]

    crop_fertilizer_advice = build_crop_fertilizer_advice(
        predicted_crop
    )

    return render_dashboard(
        result=recommendations,
        values=values,
        crop_fertilizer_advice=crop_fertilizer_advice
    )


# --------------------------------------------------
# RUN FLASK APPLICATION
# --------------------------------------------------

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False
    )
