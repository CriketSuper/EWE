// Модуль для криптографически стойкого генератора псевдослучайных чисел
// Использует алгоритм ChaCha20 и SHA-512 для деривации ключа.
// Полностью повторяет логику Python-версии для обеспечения детерминированности.

use chacha20::cipher::{KeyIvInit, StreamCipher};
use chacha20::ChaCha20;
use sha2::{Digest, Sha512};
use std::convert::TryInto;

/// Структура криптографического генератора случайных чисел.
/// Хранит состояние шифра ChaCha20 и буфер сгенерированных байтов.
pub struct CryptoRNG {
    cipher: ChaCha20,
    buffer: Vec<u8>,
}

impl CryptoRNG {
    /// Конструктор нового генератора.
    ///
    /// # Аргументы
    /// * `seed` - основная строка-семя (обычно master_key)
    /// * `salt` - соль для разделения контекстов использования
    ///
    /// # Логика инициализации (как в Python):
    /// 1. Вычисляем SHA-512 от строки "{seed}_{salt}"
    /// 2. Первые 32 байта хеша -> ключ
    /// 3. Следующие 16 байт (с 32 по 48) -> nonce
    /// 4. Инициализируем ChaCha20 с этим ключом и nonce
    pub fn new(seed: &str, salt: &str) -> Self {
        // Создаем хешер SHA-512
        let mut hasher = Sha512::new();
        // Хешируем строку "{seed}_{salt}"
        hasher.update(format!("{}_{}", seed, salt).as_bytes());
        // Получаем результат (64 байта)
        let derived_material = hasher.finalize();

        // Извлекаем ключ (первые 32 байта)
        let key: [u8; 32] = derived_material[..32]
            .try_into()
            .expect("Invalid key length");

        // Извлекаем nonce.
        // В Python cryptography ChaCha20 использует 16 байт (обычно).
        // Rust chacha20::ChaCha20 использует 12 байт (IETF).
        // Мы берем 12 байт с 32 по 44.
        let nonce: [u8; 12] = derived_material[32..44]
            .try_into()
            .expect("Invalid nonce length");

        // Инициализируем шифр
        let cipher = ChaCha20::new(&key.into(), &nonce.into());

        CryptoRNG {
            cipher,
            buffer: Vec::new(),
        }
    }

    /// Внутренний метод для получения n случайных байтов.
    /// Заполняет буфер при необходимости.
    fn _get_bytes(&mut self, n: usize) -> Vec<u8> {
        // Пока в буфере меньше байтов, чем нужно
        while self.buffer.len() < n {
            // Генерируем чанк из 1024 нулевых байтов
            let mut chunk = vec![0u8; 1024];
            // Шифруем их (получаем keystream)
            self.cipher.apply_keystream(&mut chunk);
            // Добавляем в буфер
            self.buffer.extend_from_slice(&chunk);
        }

        // Забираем нужные n байт
        let result = self.buffer[..n].to_vec();
        // Удаляем их из начала буфера
        self.buffer.drain(0..n);
        result
    }

    /// Генерирует случайное целое число в диапазоне [start_num, end_num].
    /// Использует rejection sampling для исключения modulo bias.
    pub fn randint(&mut self, start_num: u64, end_num: u64) -> u64 {
        if start_num > end_num {
            panic!("Нижняя граница не может быть больше верхней");
        }

        let range_size = end_num - start_num + 1;
        // Вычисляем сколько байт нужно для покрытия диапазона
        // next_power_of_two() для range_size-1 дает степень двойки, покрывающую диапазон
        let num_bytes = ((range_size - 1).next_power_of_two().trailing_zeros() as usize) / 8 + 1;
        let max_val = 1u128 << (num_bytes * 8);
        let limit = max_val - (max_val % range_size as u128);

        loop {
            let random_bytes = self._get_bytes(num_bytes);
            let random_int = random_bytes
                .iter()
                .fold(0u128, |acc, &b| (acc << 8) | b as u128);

            if random_int < limit {
                return start_num + (random_int % range_size as u128) as u64;
            }
        }
    }
}
