import hashlib
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms

class CryptoRNG:
    """
    Криптографический класс
    """
    def __init__(self, seed: str, salt: str) -> None:
        derived_material = hashlib.sha512(f"{seed}_{salt}".encode('utf-8')).digest()
        key = derived_material[:32]
        nonce = derived_material[32:48]
        cipher = Cipher(algorithms.ChaCha20(key, nonce), mode=None)
        self._encryptor = cipher.encryptor()
        self._buffer = b''
        
    def _get_bytes(self, n: int) -> bytes:
        while len(self._buffer) < n:
            keystream_chunk = self._encryptor.update(bytes(1024))
            self._buffer += keystream_chunk
            
        result = self._buffer[:n]
        self._buffer = self._buffer[n:]
        
        return result
    
    def randint(self, start_num: int, end_num: int) -> int:
        if start_num > end_num: 
            raise ValueError("Нижняя граница не может быть больше верхней")
        
        range_size = end_num - start_num + 1
        num_bytes = (range_size - 1).bit_length() // 8 + 1
        max_val = (1 << (num_bytes * 8))
        limit = max_val - (max_val % range_size)
        
        while True:
            random_bytes = self._get_bytes(num_bytes)
            random_int = int.from_bytes(random_bytes, 'big')
            
            if random_int < limit:
                return start_num + (random_int % range_size)