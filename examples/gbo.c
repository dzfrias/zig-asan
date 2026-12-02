int x = 0;

int main() {
  *(&x + 1) = 0;
  return 0;
}
