// The port vs nipponjo's Python text front end (fixtures/phonetiser-golden.json).   node --test frontend/
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { arabicToBuckwalter, buckwalterToArabic } from './buckwalter.js';
import { processUtterance } from './phonetise.js';
import { prepareArabicText } from './prepare-text.js';
import { isSpokenToken } from './symbols.js';
import { arabicToTokens, phonemesToTokens, tokensToIds } from './tokenize.js';

const CASES = JSON.parse(readFileSync(new URL('./fixtures/phonetiser-golden.json', import.meta.url))).cases;

test('has golden cases to compare against', () => {
  assert.ok(CASES.length >= 40);
});

for (const golden of CASES) {
  test(golden.text, () => {
    assert.equal(arabicToBuckwalter(golden.text), golden.buckwalter, 'Buckwalter');
    assert.equal(processUtterance(golden.buckwalter), golden.phonemes, 'phonemes');
    assert.deepEqual(phonemesToTokens(golden.phonemes), golden.tokens, 'tokens from phonemes');
    assert.deepEqual(arabicToTokens(golden.text), golden.tokens, 'tokens from text');
    assert.deepEqual(tokensToIds(golden.tokens).ids, golden.ids, 'ids');
  });
}

test('round-trips Buckwalter back to Arabic', () => {
  assert.equal(buckwalterToArabic(arabicToBuckwalter('اَلسَّلامُ عَلَيكُم')), 'اَلسَّلامُ عَلَيكُم');
});

test('drops and reports tokens the model does not know', () => {
  assert.deepEqual(tokensToIds(['b', 'zz9', '_eos_']), { ids: [10, 1], unknownTokens: ['zz9'] });
});

test('finds sound in Arabic letters and none in digits, Latin letters or punctuation alone', () => {
  assert.equal(arabicToTokens(prepareArabicText('سَلَامٌ')).some(isSpokenToken), true);
  assert.equal(arabicToTokens(prepareArabicText('١٩٤٨ MIT ، ؟')).some(isSpokenToken), false);
});

test('keeps Latin letters and ASCII symbols from being read as transliteration', () => {
  assert.equal(prepareArabicText('عَامَ MIT* $x'), 'عَامَ');
  assert.equal(prepareArabicText('قَالَ: نَعَمْ؟'), 'قَالَ, نَعَمْ?');
});
