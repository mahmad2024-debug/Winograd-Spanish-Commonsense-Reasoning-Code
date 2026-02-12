# LatinoGrande Winogrande Evaluation using GPT

This project evaluates GPT models on the LatinoGrande Winogrande-style
dataset using flat binary classification.

## Task Description

The system evaluates sentence plausibility in Spanish by performing:

-   Flat Classification (Correct vs Incorrect)

## Model Used

-   GPT-4o-mini
-   Few-shot prompting
-   Temperature = 0

## Project Structure

latinogrande-gpt-evaluation/ │ ├── main.py ├── requirements.txt ├──
README.md └── data/

## Installation

``` bash
git clone https://github.com/yourusername/latinogrande-gpt-evaluation.git
cd latinogrande-gpt-evaluation
pip install -r requirements.txt
```

## Set API Key

Windows:

``` bash
setx OPENAI_API_KEY "your-api-key"
```

Mac/Linux:

``` bash
export OPENAI_API_KEY="your-api-key"
```

## Run

``` bash
python main.py
```

## Output

-   GPT_Flat_Results.xlsx
-   Accuracy printed in terminal

## Notes

-   Never upload your API key.
-   Place dataset inside the `data/` folder.
