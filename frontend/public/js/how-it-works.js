// Fills the category list on the How it works page.
const list = document.getElementById("category-list");

for (const category of CATEGORIES) {
  const item = document.createElement("li");
  const text = document.createElement("div");
  const name = document.createElement("h3");
  const explanation = document.createElement("p");
  name.textContent = category.name;
  explanation.textContent = category.explanation;
  text.append(name, explanation);
  item.append(createDrawing(category), text);
  list.append(item);
}

document.getElementById("category-count").textContent = CATEGORIES.length;
