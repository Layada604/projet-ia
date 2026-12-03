import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split


VARIABLES = ["weight", "horsepower", "cylinders"]
TARGET = "conso_l100km"


def train_ai(path="cars.csv"):

    cars = pd.read_csv(path)

    X = cars[VARIABLES]
    y = cars[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    modele = LinearRegression()
    modele.fit(X_train, y_train)

    test = cars.loc[X_test.index]

    return modele, test


def read_propositions(text):

    text = text.replace(",", ".")

    try:
        nombre = float(text)

        if nombre > 0:
            return nombre
        else:
            return None

    except ValueError:
        return None


def compare(proposition_player, proposition_ai, real_value):

    erreur_player = abs(proposition_player - real_value)
    erreur_ai = abs(proposition_ai - real_value)

    if erreur_player < erreur_ai:
        return "player"

    elif erreur_ai < erreur_player:
        return "ai"

    else:
        return "draw"


def play_game(modele, test, nb_rounds=5):

    cars = test.sample(nb_rounds)

    score_player = 0
    score_ai = 0

    errors_player = []
    errors_ai = []

    for _, car in cars.iterrows():

        print()
        print("Voiture :", car["name"])
        print("Poids :", car["weight"], "kg")
        print("Puissance :", car["horsepower"], "ch")
        print("Cylindrée :", car["cylinders"], "cm3")

        proposition_player = None

        while proposition_player is None:

            text = input("Votre estimation (L/100 km) : ")

            proposition_player = read_propositions(text)

        proposition_ai = modele.predict(
            pd.DataFrame([car[VARIABLES]])
        )[0]

        real_value = car[TARGET]

        winner = compare(
            proposition_player,
            proposition_ai,
            real_value
        )

        error_player = abs(proposition_player - real_value)
        error_ai = abs(proposition_ai - real_value)

        errors_player.append(error_player)
        errors_ai.append(error_ai)

        if winner == "player":
            score_player += 1

        elif winner == "ai":
            score_ai += 1

        print(
            "Vraie conso :", real_value,
            "| Vous :", proposition_player,
            "| IA :", round(proposition_ai, 1),
            "| gagnant :", winner
        )

        print("Score : vous", score_player, "-", score_ai, "IA")


    print()
    print("Partie terminée !")

    print(
        "Votre erreur moyenne :",
        sum(errors_player) / len(errors_player),
        "L/100 km"
    )

    print(
        "Erreur moyenne de l'IA :",
        sum(errors_ai) / len(errors_ai),
        "L/100 km"
    )


if __name__ == "__main__":

    modele, test = train_ai()

    play_game(modele, test)