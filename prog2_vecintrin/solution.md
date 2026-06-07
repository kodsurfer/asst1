Разберём задачу по частям — сначала идея, потом код.

## Главная сложность

Последовательный `clampedExpSerial` для каждого элемента крутит цикл `while`, причём **разное число раз** — столько, какой показатель степени `exponents[i]`. Когда мы переходим к SIMD, в одном векторе лежат сразу `VECTOR_WIDTH` элементов с **разными** показателями. Значит, цикл должен работать, пока хоть в одной полосе (lane) ещё остались итерации, но умножать только те полосы, которым это ещё нужно. Именно для этого нужны **маски**: маска с нулём в полосе означает «эту полосу не трогаем».

## Структура векторной версии

Идея: завести `result = 1` во всех полосах и умножать на `x` ровно `y` раз. Это автоматически обрабатывает случай `y == 0` (result остаётся 1) и эквивалентно серийной версии.

```cpp
void clampedExpVector(float* values, int* exponents, float* output, int N) {
  float clamp = 9.999999f;

  for (int i = 0; i < N; i += VECTOR_WIDTH) {
    // Сколько полос реально валидны (важно для последнего блока)
    int width = (N - i) < VECTOR_WIDTH ? (N - i) : VECTOR_WIDTH;
    __cs149_mask maskAll = _cs149_init_ones(width);

    __cs149_vec_float x, result, clampVal;
    __cs149_vec_int   y, count, zero, one;

    _cs149_vload_float(x, values + i, maskAll);     // x = values
    _cs149_vload_int  (y, exponents + i, maskAll);  // y = exponents

    _cs149_vset_float(result, 1.f, maskAll);        // result = 1
    _cs149_vmove_int (count, y, maskAll);           // count = y
    _cs149_vset_int  (zero, 0, maskAll);
    _cs149_vset_int  (one,  1, maskAll);
    _cs149_vset_float(clampVal, clamp, maskAll);

    // Какие полосы ещё должны умножать (count > 0)
    __cs149_mask maskActive;
    _cs149_vgt_int(maskActive, count, zero, maskAll);

    // Крутим, пока хоть одна полоса активна
    while (_cs149_cntbits(maskActive) > 0) {
      _cs149_vmult_float(result, result, x, maskActive); // только активные
      _cs149_vsub_int   (count, count, one, maskActive); // count--
      _cs149_vgt_int    (maskActive, count, zero, maskAll);
    }

    // Клэмпинг: где result > clamp, ставим clamp
    __cs149_mask maskClamp;
    _cs149_vgt_float(maskClamp, result, clampVal, maskAll);
    _cs149_vset_float(result, clamp, maskClamp);

    _cs149_vstore_float(output + i, result, maskAll);
  }
}
```

Ключевые моменты:

**`_cs149_cntbits(maskActive)`** считает число единиц в маске. Цикл `while` завершается, только когда у всех полос `count` дошёл до нуля — то есть его длина определяется максимальным показателем в блоке.

**Условие выхода через перевычисление маски.** После каждого `count--` заново считаем `maskActive = (count > 0)`. Полоса, дошедшая до нуля, выпадает из дальнейших умножений.

**Клэмпинг** делается сравнением `result > 9.999999`, которое выдаёт маску, и затем `vset` по этой маске.

## Случай, когда N не кратно VECTOR_WIDTH

Это та самая ловушка, которую ловит `./myexp -s 3`. Если в последнем блоке осталось, скажем, 3 элемента, а ширина вектора 4, то четвёртая полоса будет читать/писать за границей массива. Решение — `_cs149_init_ones(width)`, где `width = min(N - i, VECTOR_WIDTH)`. Тогда «лишние» полосы замаскированы во всех операциях, включая load и store, и мусор не трогается. Обязательно прогоните `-s 3`, чтобы убедиться, что хвост обрабатывается верно.

## Часть 2: утилизация при росте VECTOR_WIDTH

Прогоните `./myexp -s 10000` для ширин 2, 4, 8, 16 (меняя `#define VECTOR_WIDTH` в `CS149intrin.h`) и запишите Vector Utilization. Вы увидите, что **утилизация падает** с ростом ширины.

Причина — дивергенция. Цикл `while` для блока крутится столько раз, сколько нужно полосе с **самым большим** показателем степени. Полосы с маленькими показателями давно «закончили» и простаивают замаскированными, пока ждут самую долгую. Чем шире вектор, тем больше элементов сгруппировано вместе и тем выше вероятность, что среди них окажется хотя бы один большой показатель. Значит, больше полос простаивает вхолостую → средняя доля включённых полос падает.

## Extra credit: arraySumVector

Цель — `O(N/VECTOR_WIDTH + log2(VECTOR_WIDTH))`. Делается в два этапа:

```cpp
float arraySumVector(float* values, int N) {
  __cs149_mask maskAll = _cs149_init_ones();
  __cs149_vec_float accum, v;
  _cs149_vset_float(accum, 0.f, maskAll);

  // Этап 1: N/VECTOR_WIDTH сложений в вектор-аккумулятор
  for (int i = 0; i < N; i += VECTOR_WIDTH) {
    _cs149_vload_float(v, values + i, maskAll);
    _cs149_vadd_float(accum, accum, v, maskAll);
  }

  // Этап 2: свернуть VECTOR_WIDTH полос в одно число за log2(WIDTH) шагов
  for (int w = VECTOR_WIDTH; w > 1; w /= 2) {
    _cs149_hadd_float(accum, accum);        // суммирует соседние пары
    _cs149_interleave_float(accum, accum);  // перетасовывает полосы
  }

  float result[VECTOR_WIDTH];
  _cs149_vstore_float(result, accum, maskAll);
  return result[0]; // итоговая сумма в нулевой полосе
}
```

Первый цикл — `N/VECTOR_WIDTH` векторных сложений, в конце в `accum` лежат `VECTOR_WIDTH` частичных сумм. Второй цикл — классическая древовидная редукция: `hadd` складывает соседние пары, `interleave` переставляет полосы так, чтобы на следующем шаге снова складывались нужные пары. За `log2(VECTOR_WIDTH)` шагов полная сумма оказывается в полосе 0. Здесь предполагается, что `VECTOR_WIDTH` делит `N` нацело (как и разрешено в условии), поэтому маска везде полная.

## Практические советы по отладке

Запускайте `./myexp -l` — он выведет лог всех векторных инструкций; смотрите на «Total Vector Instructions» как на метрику производительности. Если результат расходится с `gold`, программа покажет первый неверный элемент с таблицей входов/выходов — обычно это либо забытая маска в каком-то умножении, либо неверная обработка хвоста (`-s 3`), либо клэмпинг сделан до завершения всех умножений.
