const languages = document.querySelectorAll('[data-lang]');
function setLanguage(code) {
  document.documentElement.lang = code;
  languages.forEach(button => button.setAttribute('aria-pressed', button.dataset.lang === code));
}
languages.forEach(button => button.addEventListener('click', () => {
  setLanguage(button.dataset.lang);
  try { localStorage.setItem('academic-language', button.dataset.lang); } catch {}
}));
try {
  const saved = localStorage.getItem('academic-language');
  if (['ja','zh-CN','en'].includes(saved)) setLanguage(saved);
} catch {}

// Synthetic service levels at 0, 10, 20 and 30 days. Integrate the deficit by trapezoids.
const scenarios = [[.2, .4, .75, 1], [.2, .7, .95, 1]];
const choices = document.querySelectorAll('[data-curve]');
function showSequence(index) {
  const levels = scenarios[index];
  const xy = levels.map((value,i) => [49 + 116 * i, 176 - 156 * value]);
  const path = xy.map(([x,y]) => x + ' ' + y).join('L');
  document.querySelector('#curve').setAttribute('d','M' + path);
  document.querySelector('#loss').setAttribute('d','M49 20L' + path + 'Z');
  document.querySelector('#points').innerHTML = xy.map(([x,y]) =>
    '<circle cx="'+x+'" cy="'+y+'" r="4.5"/>').join('');
  const deficit = levels.slice(1).reduce((sum,v,i) => sum + 10 * (1 - (levels[i]+v)/2), 0);
  document.querySelector('#total').textContent = deficit.toFixed(1);
  choices.forEach((button,i) => button.setAttribute('aria-pressed',i === index));
}
choices.forEach((button,i) => button.addEventListener('click',() => showSequence(i)));
showSequence(0);
