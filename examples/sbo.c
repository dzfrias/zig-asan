int main() {
  int y = 5;
  *(&y + 1) = 1;
  return 0;
}
