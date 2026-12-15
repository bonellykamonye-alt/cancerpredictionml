


const predictionForm = document.getElementById("prediction-form");

const predictButton = document.getElementById("predict-button");

const resultSection = document.getElementById("result-section");

const riskResult = document.getElementById("risk-result");

const probabilityResults = document.getElementById("probability-results");

const errorMessage = document.getElementById("error-message");




const API_URL = "http://127.0.0.1:8000/predict";




predictionForm.addEventListener("submit", async function (event) {

    // Prevent the browser from reloading the page
    event.preventDefault();

    // Clear previous errors
    errorMessage.textContent = "";
    errorMessage.classList.add("hidden");

    // Collect the input values
    const inputData = {

        Age: Number(document.getElementById("Age").value),

        Smoking: Number(document.getElementById("Smoking").value),

        Alcohol_Use: Number(document.getElementById("Alcohol_Use").value),

        Obesity: Number(document.getElementById("Obesity").value),

        Diet_Red_Meat: Number(document.getElementById("Diet_Red_Meat").value),

        Diet_Salted_Processed: Number(
            document.getElementById("Diet_Salted_Processed").value
        ),

        Fruit_Veg_Intake: Number(
            document.getElementById("Fruit_Veg_Intake").value
        ),

        Air_Pollution: Number(
            document.getElementById("Air_Pollution").value
        )

    };




    predictButton.disabled = true;
    predictButton.textContent = "Processing Prediction...";


    try {

        

        const response = await fetch(API_URL, {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify(inputData)

        });


        

        const result = await response.json();


        
        if (!response.ok) {

            let message = "Prediction request failed.";

            if (response.status === 422) {
                message = "Please check your inputs. Some values are invalid.";
            } else if (response.status >= 500) {
                message = "The prediction server encountered an error.";
            }

            throw new Error(message);
        }


        

        riskResult.textContent = result.predicted_risk_level;

        // Give the result a class-specific color
        riskResult.style.color = getRiskColor(
            result.predicted_risk_level
        );


      

        probabilityResults.innerHTML = "";

        const probabilities = result.class_probabilities;

        for (const [className, probability] of Object.entries(probabilities)) {

           
            const percentage = (probability * 100).toFixed(2);

           
            const probabilityItem = document.createElement("div");
            probabilityItem.className = "probability-item";

            
            const probabilityLabel = document.createElement("div");
            probabilityLabel.className = "probability-label";

            const classLabel = document.createElement("span");
            classLabel.textContent = className;

            const percentageLabel = document.createElement("span");
            percentageLabel.textContent = `${percentage}%`;

            probabilityLabel.appendChild(classLabel);
            probabilityLabel.appendChild(percentageLabel);

            
            const probabilityTrack = document.createElement("div");
            probabilityTrack.className = "probability-track";

            
            const probabilityFill = document.createElement("div");
            probabilityFill.className = "probability-fill";

            probabilityFill.style.width = "0%";

            probabilityTrack.appendChild(probabilityFill);

            // Assemble the probability component
            probabilityItem.appendChild(probabilityLabel);
            probabilityItem.appendChild(probabilityTrack);

            probabilityResults.appendChild(probabilityItem);

            // Animate the bar after inserting it into the page
            requestAnimationFrame(() => {
                probabilityFill.style.width = `${percentage}%`;
            });

        }


        

        resultSection.classList.remove("hidden");

        // Scroll smoothly to the results
        resultSection.scrollIntoView({
            behavior: "smooth",
            block: "start"
        });

    }


    

    catch (error) {

        errorMessage.textContent =
            error.message === "Failed to fetch"
                ? "Unable to connect to the API. Make sure FastAPI is running."
                : error.message;

        errorMessage.classList.remove("hidden");

    }



    finally {

        predictButton.disabled = false;

        predictButton.textContent = "Generate Prediction →";

    }

});




function getRiskColor(riskLevel) {

    switch (riskLevel.toLowerCase()) {

        case "low":
            return "#35d39a";

        case "medium":
            return "#42d9ed";

        case "high":
            return "#ff6b75";

        default:
            return "#20c6b7";

    }

}
