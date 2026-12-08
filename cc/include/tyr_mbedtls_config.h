// Additions to Mbed TLS's default configuration, included through
// MBEDTLS_USER_CONFIG_FILE by Mbed TLS itself and by every file that includes
// its headers. Lean tasks may run requests on several threads at once, and
// Mbed TLS shares state between connections only under these locks.
#define MBEDTLS_THREADING_C
#define MBEDTLS_THREADING_PTHREAD
