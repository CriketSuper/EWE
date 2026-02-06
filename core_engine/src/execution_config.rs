use rayon::ThreadPool;

#[derive(Clone, Debug)]
pub struct ExecutionConfig {
    // Число CPU потоков для Rayon (None = дефолтный пул)
    pub cpu_threads: Option<usize>,
    // Высота полосы по Y для GPU (None = дефолт)
    pub gpu_stripe_height: Option<u32>,
    // Предпочитать GPU, если доступен
    pub prefer_gpu: bool,
}

impl Default for ExecutionConfig {
    fn default() -> Self {
        Self {
            cpu_threads: None,
            gpu_stripe_height: None,
            prefer_gpu: true,
        }
    }
}

pub fn build_thread_pool(cpu_threads: Option<usize>) -> Option<ThreadPool> {
    cpu_threads.map(|threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads.max(1))
            .build()
            .expect("Failed to build rayon thread pool")
    })
}

pub fn effective_threads(pool: Option<&ThreadPool>) -> usize {
    match pool {
        Some(p) => p.current_num_threads(),
        None => rayon::current_num_threads(),
    }
}
