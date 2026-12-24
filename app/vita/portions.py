"""Porción normal de los alimentos que dice la persona. Sin modelo y sin nutrientes.

Los gramos dichos se conservan. Si faltan, se usa una porción corriente por la cantidad
dicha. Un alimento fuera de la tabla no se aproxima a otro: se pregunta. Las calorías y
macros las calcula BACK con la clave del diccionario y los gramos.
"""

import re
from typing import NamedTuple

from app.vita.routing import normalize


class Food(NamedTuple):
    key: str
    """Nombre exacto en el diccionario nutricional de BACK."""
    grams: int
    """Una unidad o una porción corriente."""
    names: str
    slice: int = 0
    cup: int = 0


class Portion(NamedTuple):
    name: str
    """Palabras de la persona."""
    key: str | None
    grams: int | None
    estimated: bool


# El nombre genérico usa la variedad corriente que BACK ya tiene: arroz y pan blancos.
_FOODS = (
    Food("french_fries", 115, r"papas? fritas?|papas a la francesa|french fries|fries"),
    Food("fried_chicken", 140, r"pollo frito|fried chicken"),
    Food("grilled chicken", 120, r"pollo a la (?:plancha|parrilla)|grilled chicken"),
    Food("chicken nuggets", 96, r"nuggets(?: de pollo)?|chicken nuggets"),
    Food("Pechuga de pollo", 120, r"pechugas?(?: de pollo)?|chicken breasts?"),
    Food("Pechuga de pavo", 120, r"pechugas? de pavo|pavo|turkey breasts?|turkey"),
    Food("mac and cheese", 200, r"macarrones con queso|mac and cheese"),
    Food("Mantequilla de maní", 32, r"(?:mantequilla|crema) de (?:mani|cacahuate)|peanut butter"),
    Food("Avena en hojuelas", 40, r"(?:avena en )?hojuelas de avena|avena en hojuelas|rolled oats"),
    Food("oatmeal", 240, r"avena|oatmeal|oats", cup=240),
    Food("Pan integral", 35, r"pan(?:es)? integral(?:es)?|(?:whole[- ]wheat|brown) bread", 35),
    Food("white bread", 27, r"pan(?:es)? blancos?|white bread", 27),
    Food("white bread", 27, r"pan(?:es)?|bread", 27),
    Food("toast", 24, r"tostadas?|pan tostado|toasts?", 24),
    Food("Arepa de maíz", 80, r"arepas?(?: de maiz)?|corn arepas?"),
    Food("egg", 50, r"huevos?(?: (?:cocidos?|duros?))?|(?:boiled )?eggs?"),
    Food("eggs", 50, r"huevos revueltos|scrambled eggs"),
    Food("plain yogurt", 170, r"yogu?r(?:t|es)?(?: natural)?|(?:plain )?yogh?urt"),
    Food("Yogur griego natural", 170,
         r"yogu?r(?:t)? griego(?: natural)?|(?:plain )?greek yogh?urt"),
    Food("Queso fresco bajo en grasa", 30, r"queso fresco|low[- ]fat fresh cheese", 30),
    Food("cheese", 28, r"quesos?|cheese", 28),
    Food("Banano", 120, r"bananos?|bananas?"),
    Food("Manzana", 150, r"manzanas?|apples?"),
    Food("Naranja", 130, r"naranjas?|oranges?"),
    Food("Frutos rojos", 150, r"frutos rojos|mixed berries|berries", cup=150),
    Food("Papaya", 145, r"papayas?", cup=145),
    Food("Mango", 165, r"mangos?|mangoes", cup=165),
    Food("Plátano maduro", 120, r"(?:platanos?|tajadas de platano) maduros?|ripe plantains?"),
    Food("Yuca cocida", 120, r"yucas?(?: cocidas?)?|cassava"),
    Food("Batata cocida", 130, r"batatas?(?: cocidas?)?|camotes?|sweet potato(?:es)?"),
    Food("potato", 150, r"papas?(?: cocidas?)?|patatas?|(?:boiled )?potato(?:es)?"),
    Food("rice", 150, r"arroz(?: blanco| cocido)?|(?:white |cooked )?rice", cup=158),
    Food("pasta", 180, r"pastas?|spaghetti|espaguetis?", cup=140),
    Food("Quinoa cocida", 150, r"quinoa|quinua", cup=185),
    Food("Lentejas cocidas", 180, r"lentejas?|lentils?", cup=198),
    Food("Garbanzos cocidos", 160, r"garbanzos?|chickpeas?", cup=164),
    Food("beans", 170, r"frijol(?:es)?(?: negros)?|(?:black )?beans", cup=172),
    Food("steak", 120, r"bistecs?|steaks?"),
    Food("chicken", 120, r"pollo|chicken"),
    Food("pork", 120, r"(?:carne de )?cerdo|pork"),
    Food("Salmón", 120, r"salmon"),
    Food("Atún en agua", 100, r"atun en agua|tuna in water"),
    Food("fish", 120, r"pescado|fish|tilapia"),
    Food("Tofu firme", 100, r"tofu(?: firme)?|firm tofu"),
    Food("Aguacate", 70, r"aguacates?|avocados?", 35),
    Food("Almendras", 28, r"almendras?|almonds?"),
    Food("peanuts", 28, r"mani(?:es)?|cacahuates?|peanuts?"),
    Food("Semillas de chía", 12, r"(?:semillas de )?chia|chia seeds"),
    Food("Aceite de oliva", 14, r"aceite de oliva|olive oil"),
    Food("vegetable soup", 245, r"sopas? de (?:verduras?|vegetales)|vegetable soups?", cup=245),
    Food("walnuts", 28, r"nuez|nueces|walnuts?"),
    Food("mixed nuts", 28, r"frutos secos|mixed nuts|nuts"),
    Food("corn tortilla", 25, r"tortillas? de maiz|corn tortillas?"),
    Food("salad", 85, r"ensaladas?(?: verdes?)?|(?:green )?salads?"),
    Food("broccoli", 90, r"brocoli|broccoli"),
    Food("carrot", 60, r"zanahorias?|carrots?"),
    Food("bacon", 16, r"tocinos?|tocinetas?|bacon", 8),
    Food("pizza", 107, r"pizzas?", 107),
    Food("hamburger", 110, r"hamburguesas?|hamburgers?|burgers?"),
    Food("taco", 100, r"tacos?"),
    Food("burrito", 200, r"burritos?"),
    Food("quesadilla", 140, r"quesadillas?"),
    Food("lasagna", 250, r"lasanas?|lasagn[ae]s?"),
    Food("pancakes", 40, r"panqueques?|pancakes?"),
    Food("waffles", 75, r"waffles?"),
    Food("bagel", 100, r"bagels?"),
    Food("donut", 60, r"donas?|donuts?|doughnuts?"),
    Food("cookie", 16, r"galletas?|cookies?"),
    Food("brownie", 50, r"brownies?"),
    Food("ice cream", 66, r"helados?|ice cream", cup=132),
    Food("milk", 240, r"leche(?: entera)?|(?:whole )?milk", cup=240),
    Food("coffee", 200, r"cafes?(?: negros?)?|tintos?|(?:black )?coffees?", cup=240),
)
_NUMBERS = {
    "medio": 0.5, "media": 0.5, "half": 0.5, "half a": 0.5, "half an": 0.5,
    "unos": 1, "unas": 1, "un": 1, "una": 1, "uno": 1, "a": 1, "an": 1, "one": 1,
    "un par de": 2, "a couple of": 2,
    "dos": 2, "two": 2, "tres": 3, "three": 3, "cuatro": 4, "four": 4, "cinco": 5, "five": 5,
    "seis": 6, "six": 6, "siete": 7, "seven": 7, "ocho": 8, "eight": 8, "nueve": 9, "nine": 9,
    "diez": 10, "ten": 10, "doce": 12, "twelve": 12,
}
_WORDS = "|".join(sorted(map(re.escape, _NUMBERS), key=len, reverse=True))
# «Comí huevos» sin cantidad. Uno solo no es una porción corriente.
_PAIRS = {"egg", "eggs", "toast", "white bread", "Pan integral", "pancakes", "cookie",
          "taco", "corn tortilla"}
_GRAMS = r"(?P<{0}>\d{{1,4}}) ?(?:g|grs?|gramos?|grams?)"
_ITEM = re.compile(
    r"(?:" + _GRAMS.format("before") + r"(?: (?:de|of))? "
    r"|(?:(?P<count>\d{1,2}(?:[.,]5)?|" + _WORDS + r") )?"
    r"(?:(?P<measure>porcion(?:es)?|plato|platos|tazon(?:es)?|servings?|plates?|bowls?|"
    r"tazas?|cups?|vasos?|glass(?:es)?|rebanadas?|tajadas?|rodajas?|slices?|"
    r"cucharadas?|tablespoons?) (?:de |of )?)?"
    r"(?:(?:el|la|los|las|the|some|algo de|un poco de|poco de|a bit of) )?)"
    r"(?P<name>[a-z][a-z' -]*?)"
    r"(?:[: ]+" + _GRAMS.format("after") + r")?"
)
_SPLIT = re.compile(r"\s*(?:,| y | e | con | and | with | mas )\s*(?:(?:y|con|and|with) )?")
_COFFEE_MILK = re.compile(r"cafes? con leche|coffees? with milk")


def find_food(name: str) -> Food | None:
    """Coincidencia del nombre completo. «Queso azul» o «sopa» no se acercan a otro."""
    return next((food for food in _FOODS if re.fullmatch(food.names, name)), None)


def _quantity(food: Food, count: float, measure: str | None) -> int:
    measure = measure or ""
    if re.match(r"taza|cup|vaso|glass", measure):
        base = food.cup or food.grams
    elif re.match(r"rebanada|tajada|rodaja|slice", measure):
        base = food.slice or food.grams
    elif re.match(r"cucharada|tablespoon", measure):
        base = 15
    else:
        base = food.grams
    return round(base * count)


def _portion(text: str) -> Portion | None:
    match = _ITEM.fullmatch(text)
    if not match:
        return None
    name = match["name"].strip()
    if not name or len(name.split()) > 5 or (match["before"] and match["after"]):
        return None
    food = find_food(name)
    if literal := match["before"] or match["after"]:
        grams, estimated = int(literal), False
    elif food:
        raw = match["count"]
        count = 1.0
        if food.key in _PAIRS and name.endswith("s") and raw in (None, "unos", "unas"):
            count = 2.0
        elif raw:
            count = float(_NUMBERS[raw] if raw in _NUMBERS else raw.replace(",", "."))
        grams, estimated = _quantity(food, count, match["measure"]), True
    else:
        return Portion(name, None, None, True)
    if not 1 <= grams <= 5000:
        return None
    return Portion(name, food.key if food else None, grams, estimated)


def read_foods(text: str) -> list[Portion] | None:
    """Lista dicha completa. None si una parte no es un alimento con su cantidad."""
    spoken = " ".join(normalize(text).strip().strip(".!").split())
    spoken = _COFFEE_MILK.sub("cafe_leche", spoken)
    foods = []
    for part in _SPLIT.split(spoken):
        part = part.strip()
        if not part:
            return None
        if "cafe_leche" in part:
            # Una taza repartida. Contarla como café y leche completos duplicaría el volumen.
            cup = _portion(part.replace("cafe_leche", "cafe"))
            if not cup or not cup.estimated:
                return None
            half = max(1, cup.grams * 3 // 5)
            english = "coffee" in normalize(text)
            foods += [
                Portion("coffee" if english else "café", "coffee", half, True),
                Portion("milk" if english else "leche", "milk", half, True),
            ]
            continue
        item = _portion(part)
        if item is None:
            return None
        foods.append(item)
    return foods if 1 <= len(foods) <= 12 else None


def said_portion(name: str, text: str) -> Portion | None:
    """Porción de un alimento que el modelo identificó. None si la persona no lo dijo."""
    spoken = " ".join(normalize(text).split())
    name = " ".join(normalize(name).split())
    if not name or not re.search(r"[a-z]", name):
        return None
    for match in re.finditer(rf"(?<!\w){re.escape(name)}(?!\w)", spoken):
        # Se prueba la frase más larga que termina o empieza en el alimento.
        before = re.split(r",| y | e | con | and | with |[.;:!?]", spoken[: match.start()])[-1]
        words = before.split()
        after = re.match(r"[: ]+\d{1,4} ?(?:g|grs?|gramos?|grams?)\b", spoken[match.end() :])
        tail = match.group() + (after.group() if after else "")
        for start in range(len(words) + 1):
            item = _portion(" ".join([*words[start:], tail]))
            if item and item.name == name:
                return item._replace(name=_as_said(name, text))
    return None


def _as_said(name: str, text: str) -> str:
    """Devuelve las tildes que quita la comparación: la persona lee y oye este nombre."""
    said = re.findall(r"[^\W_]+", text.casefold())
    plain, target = [normalize(word) for word in said], name.split()
    for start in range(len(said) - len(target) + 1):
        if plain[start : start + len(target)] == target:
            return " ".join(said[start : start + len(target)])
    return name


_REVISION_LEAD = re.compile(
    r"^(?:(?:no|perdon|disculpa|sorry|mejor|en realidad|actually|i mean|digo|corrige|"
    r"correccion|wait|espera)[ ,.]+)+"
)
_WERE = r"(?:(?:eran|era|fueron|fue|comi|son|it was|they were|there were|i had|i ate|were|was) )?"
_WITHOUT = re.compile(
    r"(?:sin|quita|no comi|no habia|without|remove|i didn't (?:eat|have)|there was no) "
    r"(?:(?:el|la|los|las|the|any) )?(?P<name>[a-z' -]+)"
)


def revise(previous: list[dict], text: str) -> list[dict] | None:
    """«No, eran tres huevos» sobre la propuesta vigente. None si la frase pide otra cosa."""
    spoken = " ".join(normalize(text).strip().strip(".!").split())
    lead = _REVISION_LEAD.match(spoken + " ")
    if not previous or not lead:
        # «No comí arroz» ya empieza por la propia corrección.
        if not previous or not _WITHOUT.fullmatch(spoken):
            return None
        rest = spoken
    else:
        rest = spoken if _WITHOUT.fullmatch(spoken) else spoken[lead.end() :].strip()
    foods = [dict(food) for food in previous]
    if removed := _WITHOUT.fullmatch(rest):
        target = _index(foods, removed["name"].strip())
        if target is None or len(foods) == 1:
            return None
        foods.pop(target)
        return foods
    rest = re.sub("^" + _WERE, "", rest)
    changes = read_foods(rest) if rest else None
    if not changes or any(item.key is None for item in changes):
        return None
    for item in changes:
        target = _index(foods, item.name, item.key)
        if target is None:
            # «No, era pan integral» solo es inequívoco si había un alimento.
            if len(foods) != 1 or len(changes) != 1:
                return None
            target = 0
        foods[target] = item._replace(name=_as_said(item.name, text))._asdict()
    return foods


def revise_meal(proposals: list[dict], text: str) -> tuple[str, list[dict]] | None:
    """Comida y alimentos corregidos sobre la propuesta vigente. Siempre se vuelve a proponer."""
    from app.voice.meal_report import meal_moment

    if len(proposals) != 1 or not (foods := proposals[0].get("foods")):
        return None
    code = (proposals[0].get("meal") or {}).get("mealCode")
    if not code:
        return None
    if changed := revise(foods, text):
        return code, changed
    spoken = " ".join(normalize(text).strip().strip(".!").split()) + " "
    lead = _REVISION_LEAD.match(spoken)
    moment = meal_moment(spoken[lead.end() :]) if lead else ""
    return (moment, foods) if moment and moment != code else None


def _index(foods: list[dict], name: str, key: str | None = None) -> int | None:
    key = key or (food.key if (food := find_food(name)) else None)
    found = [
        i for i, food in enumerate(foods)
        if normalize(food["name"]) == normalize(name) or (key and food.get("key") == key)
    ]
    return found[0] if len(found) == 1 else None
